# Copyright (c) 2026 Antmicro <www.antmicro.com>
#
# SPDX-License-Identifier: Apache-2.0


"""
Module with wrapper for Mistral model using vLLM.
"""

from typing import Annotated, Dict, Optional, Type

from llm_document_analysis.chat.llms.model_registry import register_model
from llm_document_analysis.chat.llms.utils.long_prompt_handlers.summarize_history import (  # noqa: E501
    SummarizeHistory,
)
from llm_document_analysis.chat.llms.utils.prompts import (
    CONTEXT,
    MISTRAL_CHAT_TEMPLATE,
)
from llm_document_analysis.chat.llms.vllm.base import VLLMModel
from llm_document_analysis.config import Recommended
from llm_document_analysis.utils.resource_manager import URI


@register_model("mistral")
class MistralVLLM(VLLMModel):
    """
    Wrapper for Mistral model with vLLM backend.
    """

    def __init__(
        self,
        model_path: Annotated[
            URI, Recommended(URI("TheBloke/Mistral-7B-Instruct-v0.2-GPTQ"))
        ],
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
        max_response_len: int = 1024,
        long_prompt_handler_type: Optional[
            Type[VLLMModel.LongPromptHandler]
        ] = SummarizeHistory,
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
        return "mistral"

    # TODO (glatosinski): We should consider changing this approach to some
    # automatic collection of parameters for LLM class (otherwise it won't)
    # age well.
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
            gpu_memory_utilization: float = 0.8,
            swap_space: int = 4,
            enforce_eager: bool = False,
            max_seq_len_to_capture: int = 8192,
            disable_custom_all_reduce: bool = False,
        ):
            ...

        return __LLM_stub
