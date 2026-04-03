# Copyright (c) 2026 Antmicro <www.antmicro.com>
#
# SPDX-License-Identifier: Apache-2.0


"""
Module with wrapper for Gemma 4.
Registers `gemma-llamacpp` model.
"""

from typing import Dict, List, Optional, Type, Union

from tqdm import tqdm

from llm_document_analysis.chat.llms.base import ChatModel
from llm_document_analysis.chat.llms.llamacpp.base import LlamaCppModel
from llm_document_analysis.chat.llms.model_registry import register_model
from llm_document_analysis.chat.llms.utils.long_prompt_handlers.summarize_history import (  # noqa: E501
    SummarizeHistory,
)
from llm_document_analysis.chat.llms.utils.prompts import (
    CONTEXT,
    MISTRAL_CHAT_TEMPLATE,
)


@register_model("gemma-llamacpp")
class GemmaLlamaCpp(LlamaCppModel):
    """
    Wrapper for Gemma 4.
    """

    def __init__(
        self,
        model_path: List[str],
        chat_template: str = MISTRAL_CHAT_TEMPLATE,
        tokens: Dict[str, str] = {
            "bos_token": "<s>",
            "eos_token": "</s>",
            "bop_token": "[INST] ",
            "eop_token": " [/INST]",
            "context_prefix": CONTEXT[0],
            "context_suffix": CONTEXT[1],
        },
        max_len: int = 32 * 1024,  # 32k
        max_response_len: int = 4096,
        long_prompt_handler_type: Optional[
            Type[ChatModel.LongPromptHandler]
        ] = SummarizeHistory,
        disable_logging: bool = False,
        model_config: Optional[Dict] = {},
        sampling_config: Optional[Dict] = None,
        use_tqdm: bool = False,
        quantization: Optional[str] = None,
        gpu_memory_utilization: float = 0.8,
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
        self.vision = True

    def prepare_model(self):
        from llama_cpp import Llama
        from llama_cpp.llama_chat_format import Qwen25VLChatHandler

        chat_handler = Qwen25VLChatHandler.from_pretrained(
            repo_id=self.model_path[0],
            filename=self.model_path[2],
        )

        self.model = Llama.from_pretrained(
            repo_id=self.model_path[0],
            filename=self.model_path[1],
            n_ctx=self.max_len,
            verbose=False,
            chat_handler=chat_handler,
            **self.model_config,
        )

        self.tokenizer = None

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

        responses = []
        for i in input:
            response = self.model.create_chat_completion(
                messages=[
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": i},
                        ],
                    }
                ]
            )
            response = response["choices"][0]["message"]["content"]
            if "<channel|>" in response:
                response = response.split("<channel|>")[-1]
            responses.append(response)
        return responses

    def image_to_base64_data_uri(self, file_path):
        import base64

        with open(file_path, "rb") as img_file:
            base64_data = base64.b64encode(img_file.read()).decode("utf-8")
            return f"data:image/png;base64,{base64_data}"

    def process_image(self, path, prompt):
        uri = self.image_to_base64_data_uri(path)
        if not prompt:
            prompt = "Describe this image in detail please."
        response = self.model.create_chat_completion(
            messages=[
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt},
                        {"type": "image_url", "image_url": {"url": uri}},
                    ],
                }
            ]
        )
        response = response["choices"][0]["message"]["content"]
        if "<channel|>" in response:
            return response.split("<channel|>")[-1]
        return response

    @classmethod
    def config_name(cls) -> str:
        return "gemma"
