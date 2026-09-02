# Copyright (c) 2026 Antmicro <www.antmicro.com>
#
# SPDX-License-Identifier: Apache-2.0


"""
Module with wrapper for Llama 3.1 8B model using vLLM.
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
    LLAMA_CHAT_TEMPLATE,
)
from llm_document_analysis.chat.llms.vllm.base import VLLMModel


@register_model("llama")
class LlamaVLLM(VLLMModel):
    """
    Wrapper for Llama 3.1 8B model with vLLM backend.
    """

    def __init__(
        self,
        model_path: str,
        chat_template: str = LLAMA_CHAT_TEMPLATE,
        tokens: Dict[str, str] = {
            "bot_token": "<|begin_of_text|>",
            "eot_token": "<|end_of_text|>",
            "bos_token": "<|start_header_id|>system<|end_header_id|>\n",
            "eos_token": "<|eot_id|>",
            "bop_token": "<|start_header_id|>user<|end_header_id|>\n\n",
            "eop_token": "<|eot_id|>",
            "boa_token": "<|start_header_id|>assistant<|end_header_id|>\n",
            "eoa_token": "<|eot_id|>",
            "context_prefix": CONTEXT[0],
            "context_suffix": CONTEXT[1],
        },
        max_len: int = 8192,
        max_response_len: int = 2048,
        long_prompt_handler_type: Optional[
            Type[LongPromptHandler]
        ] = SinglePromptHandler,
        disable_logging: bool = False,
        model_config: Optional[Dict] = {},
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
        return "llama"
