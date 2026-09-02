# Copyright (c) 2026 Antmicro <www.antmicro.com>
#
# SPDX-License-Identifier: Apache-2.0


"""
Module with wrapper for TinyLlama 1.1B model for a CPU-based runtime.
Registers `tinyllama-llamacpp` model.
"""

from typing import Dict, List, Optional, Type

from llm_document_analysis.chat.llms.llamacpp.base import LlamaCppModel
from llm_document_analysis.chat.llms.model_registry import register_model
from llm_document_analysis.chat.llms.utils.long_prompt_handlers.base import (
    LongPromptHandler,
)
from llm_document_analysis.chat.llms.utils.long_prompt_handlers.chat_completions import (  # noqa: E501
    ChatCompletionsHandler,
)
from llm_document_analysis.chat.llms.utils.prompts import (
    CONTEXT,
    MISTRAL_CHAT_TEMPLATE,
)


@register_model("tinyllama-llamacpp")
class TinyLlamaCpp(LlamaCppModel):
    """
    Wrapper for TinyLlama 1.1B model.
    """

    def __init__(
        self,
        model_path: List[str],
        chat_template: str = MISTRAL_CHAT_TEMPLATE,
        tokens: Dict[str, str] = {
            "bos_token": "",
            "eos_token": "",
            "bop_token": "[INST] ",
            "eop_token": " [/INST]",
            "context_prefix": CONTEXT[0],
            "context_suffix": CONTEXT[1],
        },
        max_len: int = 2048,
        max_response_len: int = 1024,
        long_prompt_handler_type: Optional[
            Type[LongPromptHandler]
        ] = ChatCompletionsHandler,
        disable_logging: bool = False,
        model_config: Optional[Dict] = {},
        sampling_config: Optional[Dict] = None,
        use_tqdm: bool = False,
        quantization: Optional[str] = None,
        gpu_memory_utilization: float = 0.9,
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
            quantization=quantization,
            gpu_memory_utilization=gpu_memory_utilization,
        )

    @classmethod
    def config_name(cls) -> str:
        return "tinyllama"
