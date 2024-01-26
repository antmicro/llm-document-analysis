# Copyright (c) 2026 Antmicro <www.antmicro.com>
#
# SPDX-License-Identifier: Apache-2.0


"""
Module with wrapper for CausalLM models.
"""

from typing import Dict, List, Optional, Type, Union

from tqdm import tqdm

from llm_document_analysis.chat.llms.base import ChatModel
from llm_document_analysis.chat.llms.utils.long_prompt_handlers.summarize_history import (  # noqa: E501
    SummarizeHistory,
)
from llm_document_analysis.chat.llms.utils.tokenizers.huggingface import (
    HugginFaceTokenizer,
)
from llm_document_analysis.utils.logger import Logger
from llm_document_analysis.utils.resource_manager import URI


class CausalLMModel(ChatModel):
    """
    Wrapper for AutoModelForCausalLM models.
    """

    def __init__(
        self,
        model_path: URI,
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
        model_path : URI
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
        input: List[str],
        return_tokens: bool = False,
    ) -> Union[List[str], List[List[int]]]:
        responses = []
        if self.use_tqdm:
            input = tqdm(input, "Processed prompts")

        for i in input:
            tokens = self.tokenizer.encode(i, {"return_tensors": "pt"})
            Logger.debug(f"Number of tokens in prompt: {len(tokens[0])}")
            response = self.model.generate(
                tokens,
                **self.sampling_params,
            )

            if not return_tokens:
                response = "".join(
                    self.tokenizer.decode(
                        response,
                        {
                            "skip_special_tokens": True,
                        },
                    )
                )

                separators = (self.tokens["eop_token"], "assistant")
                for separator in separators:
                    if separator in response:
                        response = response.split(separator)[1].strip()
                        break

            responses.append(response)

        return responses

    @classmethod
    def config_name(cls) -> str:
        return "transformers"
