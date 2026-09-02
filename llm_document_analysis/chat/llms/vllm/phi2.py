# Copyright (c) 2026 Antmicro <www.antmicro.com>
#
# SPDX-License-Identifier: Apache-2.0


"""
Module with wrapper for Phi-2 model using vLLM.
"""

from typing import Dict, Optional, Type

from llm_document_analysis.chat.llms.model_registry import register_model
from llm_document_analysis.chat.llms.utils.long_prompt_handlers.base import (
    LongPromptHandler,
)
from llm_document_analysis.chat.llms.utils.long_prompt_handlers.single_prompt import (  # noqa: E501
    SinglePromptHandler,
)
from llm_document_analysis.chat.llms.utils.prompts import (
    CONTEXT,
    MISTRAL_CHAT_TEMPLATE,
)
from llm_document_analysis.chat.llms.vllm.base import VLLMModel


@register_model("phi-2")
class Phi2VLLM(VLLMModel):
    """
    Wrapper for Phi-2 model with vLLM backend.
    """

    def __init__(
        self,
        model_path: str,
        chat_template: str = MISTRAL_CHAT_TEMPLATE,
        tokens: Dict[str, str] = {
            "bos_token": "<s>",
            "eos_token": "</s>",
            "bop_token": " ",
            "eop_token": " ",
            "context_prefix": CONTEXT[0],
            "context_suffix": CONTEXT[1],
        },
        max_len: int = 2048,
        max_response_len: int = 256,
        long_prompt_handler_type: Optional[
            Type[LongPromptHandler]
        ] = SinglePromptHandler,
        disable_logging: bool = False,
        model_config: Optional[Dict] = None,
        sampling_config: Optional[Dict] = None,
        use_tqdm: bool = False,
    ):
        super().__init__(
            model_path,
            chat_template,
            tokens,
            max_len,
            max_response_len,
            long_prompt_handler_type=long_prompt_handler_type,
            disable_logging=disable_logging,
            model_config=model_config,
            sampling_config=sampling_config,
            use_tqdm=use_tqdm,
        )

    @classmethod
    def config_name(cls) -> str:
        return "phi_2"
