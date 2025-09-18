# Copyright (c) 2026 Antmicro <www.antmicro.com>
#
# SPDX-License-Identifier: Apache-2.0


"""
Module with wrapper for OpenAI gpt-oss-20b model.
Registers `gptoss-llamacpp` model.
"""

import json
from typing import (
    TYPE_CHECKING,
    Any,
    Dict,
    Generator,
    List,
    Optional,
    Type,
    Union,
)

import tqdm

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
from llm_document_analysis.extract.formats import SourcedParagraph
from llm_document_analysis.retrieval.storage.entry import UserId

if TYPE_CHECKING:
    from llm_document_analysis.chat.chat import Chat
    from llm_document_analysis.db import Database


@register_model("gptoss-llamacpp")
class GPTOSSLlamaCpp(LlamaCppModel):
    """
    Wrapper for OpenAI gpt-oss-20b model.
    """

    def __init__(
        self,
        model_path: List[str],
        chat_template: str = MISTRAL_CHAT_TEMPLATE,
        tokens: Dict[str, str] = {
            "bos_token": "<|startoftext|>",
            "eos_token": "<|return|>",
            "bop_token": "<|start|>",
            "eop_token": "<|end|>",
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
        self.control_sequence = [
            "<|end|>",
            "<|start|>",
            "assistant",
            "<|channel|>",
            "final",
            "<|message|>",
        ]

    def _generate(
        self,
        input: List[str],
        return_tokens: bool = False,
    ) -> Union[List[str], List[List[int]]]:
        responses = []
        if self.use_tqdm:
            input = tqdm(input, "Processed prompts")

        for i in input:
            tokens = self.model.tokenize(
                bytes(i, encoding="utf-8"), add_bos=False, special=True
            )

            outtokens = []
            for token in self.model.generate(tokens, reset=True):
                if token == self.model.token_eos():
                    break
                outtokens.append(token)

            response = str(self.model.detokenize(outtokens), encoding="utf-8")
            control_sequence = "".join(self.control_sequence)
            if control_sequence in response:
                analysis, final = response.split(control_sequence)
                responses.append((analysis, final))
            else:
                responses.append(response)

        return responses

    def _generate_stream(
        self,
        input: List[str],
        db: "Database",
        chat: "Chat",
        user_id: UserId,
        prompts: List[str],
        context: List[str],
        paragraphs: List[SourcedParagraph],
        paragraph_ids: List[int],
        query_scores: List[float],
    ) -> Generator[Any, Any, Any]:
        for i in input:
            tokens = self.model.tokenize(
                bytes(i, encoding="utf-8"), add_bos=False, special=True
            )
            reasoning = ""
            response = ""
            final = False
            index = 0
            buffer = []
            for token in self.model.generate(tokens, reset=True):
                if token == self.model.token_eos():
                    ranked_paragraphs = self.append_history(
                        db,
                        chat,
                        user_id,
                        response,
                        prompts[0],
                        i,
                        context,
                        paragraphs,
                        paragraph_ids,
                        query_scores,
                        reasoning,
                    )
                    if len(ranked_paragraphs) > 0:
                        yield json.dumps(
                            {
                                "context": [
                                    p.to_dict() for p in ranked_paragraphs
                                ]
                            }
                        )
                    break
                buffer.append(token)
                try:
                    chunk = str(
                        self.model.detokenize(buffer), encoding="utf-8"
                    )
                    buffer = []
                except UnicodeError:
                    # Multi-token UTF-8 character detected
                    # It is added to buffer and decoded with the next chunk
                    continue
                if chunk == self.control_sequence[index]:
                    index += 1
                    if index >= len(self.control_sequence):
                        final = True
                        index = 0
                elif final:
                    response += chunk
                    yield chunk
                else:
                    reasoning += chunk

    @classmethod
    def config_name(cls) -> str:
        return "gptoss"
