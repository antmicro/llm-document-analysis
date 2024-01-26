# Copyright (c) 2026 Antmicro <www.antmicro.com>
#
# SPDX-License-Identifier: Apache-2.0


"""
Module with wrapper for SmolLM-135M model using CausalLM.
"""

from typing import Dict, Optional, Type

from llm_document_analysis.chat.llms.base import ChatModel
from llm_document_analysis.chat.llms.model_registry import register_model
from llm_document_analysis.chat.llms.transformers.base import CausalLMModel
from llm_document_analysis.chat.llms.utils.long_prompt_handlers.summarize_history import (  # noqa: E501
    SummarizeHistory,
)
from llm_document_analysis.chat.llms.utils.prompts import (
    CONTEXT,
    SMOLLM_CHAT_TEMPLATE,
)
from llm_document_analysis.utils.resource_manager import URI


@register_model("smollm-transformers")
class SmolCausalLM(CausalLMModel):
    """
    Wrapper for SmolLM-135M model.
    """

    def __init__(
        self,
        model_path: URI,
        chat_template: str = SMOLLM_CHAT_TEMPLATE,
        tokens: Dict[str, str] = {
            "bos_token": "<|im_start|>system",
            "eos_token": "<|im_end|>",
            "bop_token": "<|im_start|>user",
            "eop_token": "<|im_end|>",
            "boa_token": "<|im_start|>assistant",
            "eoa_token": "<|im_end|>",
            "context_prefix": CONTEXT[0],
            "context_suffix": CONTEXT[1],
        },
        max_len: int = 2048,
        max_response_len: int = 512,
        long_prompt_handler_type: Optional[
            Type[ChatModel.LongPromptHandler]
        ] = SummarizeHistory,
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
        return "smollm"
