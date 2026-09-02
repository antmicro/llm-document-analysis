# Copyright (c) 2026 Antmicro <www.antmicro.com>
#
# SPDX-License-Identifier: Apache-2.0


"""
Module with wrapper for Mistral Small 3.1 Base for 24B model.
Uses vLLM runtime.
Registers `mistralsmall` model.
"""

from typing import Annotated, Dict, Optional, Type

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
from llm_document_analysis.config import Recommended


@register_model("mistralsmall")
class MistraSmalllVLLM(VLLMModel):
    """
    Wrapper for the base model of Mistral Small with vLLM backend.
    """

    def __init__(
        self,
        model_path: str,
        chat_template: str = MISTRAL_CHAT_TEMPLATE,
        tokens: Dict[str, str] = {
            "bos_token": "<s>",
            "eos_token": "</s>",
            "bop_token": "[INST] ",
            "eop_token": " [/INST]",
            "context_prefix": CONTEXT[0],
            "context_suffix": CONTEXT[1],
        },
        max_len: int = 4096,
        max_response_len: int = 2048,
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
        return "mistralsmall"

    @classmethod
    def _model_configuration_func(cls):
        def __LLM_stub(
            tokenizer: Optional[str] = None,
            tokenizer_mode: str = "auto",
            trust_remote_code: bool = False,
            tensor_parallel_size: int = 1,
            dtype: Annotated[str, Recommended("float16")] = "auto",
            quantization: Annotated[str, Recommended("gptq")] = None,
            revision: Optional[str] = None,
            tokenizer_revision: Optional[str] = None,
            seed: int = 0,
            gpu_memory_utilization: float = 0.9,
            swap_space: int = 4,
            enforce_eager: bool = False,
            max_seq_len_to_capture: int = 8192,
            disable_custom_all_reduce: bool = False,
        ):
            ...

        return __LLM_stub
