# Copyright (c) 2026 Antmicro <www.antmicro.com>
#
# SPDX-License-Identifier: Apache-2.0


"""
Module with wrapper for CausalLM models.
"""

from typing import Dict, Optional, Type

from llm_document_analysis.chat.llms.base import ChatModel
from llm_document_analysis.chat.llms.utils.long_prompt_handlers.summarize_history import (  # noqa: E501
    SummarizeHistory,
)
from llm_document_analysis.chat.llms.utils.tokenizers.huggingface import (
    HugginFaceTokenizer,
)
from llm_document_analysis.utils.logger import Logger


class CausalLMModel(ChatModel):
    """
    Wrapper for AutoModelForCausalLM models.
    """

    def __init__(
        self,
        model_path: str,
        chat_template: str,
        tokens: Dict[str, str],
        max_len: int,
        max_response_len: int,
        long_prompt_handler_type: Optional[
            Type[ChatModel.LongPromptHandler]
        ] = SummarizeHistory,
        disable_logging: bool = False,
        model_config: Optional[Dict] = None,
        sampling_config: Optional[Dict] = None,
        use_tqdm: bool = False,
        quantization: Optional[str] = None,
        **kwargs,
    ):
        """
        Initializes model parameters.

        Parameters
        ----------
        model_path : str
            Path to the model
        chat_template : str
            Jinja template used for formatting prompt
        tokens : Dict[str, str]
            Tokens and wrappers for chat_template
        max_len : int
            Max number of token that model can process (including response)
        max_response_len : int
            Max number of token for response
        long_prompt_handler_type : Optional[Type[ChatModel.LongPromptHandler]]
            Type of long prompts handler
        disable_logging : bool
            Disable logging from third-party dependencies
        model_config : Optional[Dict]
            Model configuration
        sampling_config : Optional[Dict]
            Sampling configuration
        use_tqdm : bool
            Whether to use tqdm
        quantization : Optional[str]
            Model's type of quatization
        **kwargs
            Ignore unused keyword arguments
        """
        super().__init__(
            model_path=model_path,
            chat_template=chat_template,
            tokens=tokens,
            max_len=max_len,
            max_response_len=max_response_len,
            long_prompt_handler_type=long_prompt_handler_type,
            disable_logging=disable_logging,
        )

        self.model_config = model_config if model_config else {}
        self.sampling_config = sampling_config if sampling_config else {}
        self.sampling_params = {
            "temperature": 0.8,
            "top_p": 0.95,
            "max_new_tokens": max_response_len,
            "do_sample": True,
            **self.sampling_config,
        }
        Logger.debug(self.sampling_params)
        self.use_tqdm = use_tqdm
        self.quantization = quantization

    def prepare_model(self):
        from transformers import AutoModelForCausalLM, AutoTokenizer

        # TODO: Add quantization config
        quantization_config = None

        self.model = AutoModelForCausalLM.from_pretrained(
            self.model_path,
            quantization_config=quantization_config,
            **self.model_config,
        )
        self.tokenizer = HugginFaceTokenizer(
            AutoTokenizer.from_pretrained(self.model_path)
        )
        self.prepare_handler()
        self.model_prepared = True

    def _generate(
        self,
        prompt: str,
        stream: bool = False,
    ) -> str:
        if stream:
            Logger.warning(
                "Streaming is not supported in transformers inference"
            )
        input = self.tokenizer.encode(prompt)
        inputs = {k: v.to(self.model.device) for k, v in input.items()}
        output = self.model.generate(
            **input,
            max_new_tokens=self.max_len,
            num_return_sequences=1,
            early_stopping=True,
        )
        return self.tokenizer.decode(output[0][len(inputs["input_ids"][0]) :])

    @classmethod
    def config_name(cls) -> str:
        return "transformers"
