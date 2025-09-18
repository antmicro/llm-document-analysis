# Copyright (c) 2026 Antmicro <www.antmicro.com>
#
# SPDX-License-Identifier: Apache-2.0


"""
Module with wrapper for llama-cpp-python models.
"""

import json
from typing import (
    TYPE_CHECKING,
    Any,
    Callable,
    Dict,
    Generator,
    Iterable,
    List,
    Optional,
    Type,
    Union,
)

from tqdm import tqdm

from llm_document_analysis import config
from llm_document_analysis.chat.history import (
    HistoryEntry,
    RankedParagraph,
)
from llm_document_analysis.chat.llms.base import ChatModel
from llm_document_analysis.chat.llms.utils.long_prompt_handlers.summarize_history import (  # noqa: E501
    SummarizeHistory,
)
from llm_document_analysis.config import Parameter
from llm_document_analysis.extract.formats import SourcedParagraph
from llm_document_analysis.retrieval.storage.entry import UserId
from llm_document_analysis.utils.logger import Logger

if TYPE_CHECKING:
    from llm_document_analysis.chat.chat import Chat
    from llm_document_analysis.db import Database


class LlamaCppModel(ChatModel):
    """
    Wrapper for LlamaCpp models.
    """

    def __init__(
        self,
        model_path: List[str],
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
        model_path : List[str]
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
        self.streaming = True

    def prepare_model(self):
        from llama_cpp import Llama

        if len(self.model_path) == 2:
            # load model from huggingface
            self.model = Llama.from_pretrained(
                repo_id=self.model_path[0],
                filename=self.model_path[1],
                n_ctx=self.max_len,
                verbose=False,
                **self.model_config,
            )
        else:
            # load model from local file
            self.model = Llama(
                model_path=self.model_path[0],
                n_ctx=self.max_len,
                verbose=False,
                **self.model_config,
            )
            self.model_path = self.model_path[0].split("/")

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

        for i in input:
            tokens = self.model.tokenize(
                bytes(i, encoding="utf-8"), add_bos=False, special=True
            )

            outtokens = []
            for token in self.model.generate(tokens, reset=True):
                if token == self.model.token_eos():
                    break
                outtokens.append(token)
            responses.append(
                str(self.model.detokenize(outtokens), encoding="utf-8")
            )

        return responses

    def append_history(
        self,
        db: "Database",
        chat: "Chat",
        user_id: UserId,
        response: str,
        prompt: str,
        full_prompt: str,
        context: List[str],
        paragraphs: List[SourcedParagraph],
        paragraph_ids: List[int],
        query_scores: List[float],
        reasoning: Optional[str] = "",
    ) -> List[RankedParagraph]:
        ranked_paragraphs = []
        if paragraphs:
            response_scores = db.retriever.score_response(paragraphs, response)
            ranked_paragraphs = [
                RankedParagraph.from_sourced(p, q, r)
                for p, q, r in zip(paragraphs, query_scores, response_scores)
            ]

        history_entry = HistoryEntry(
            response=response,
            prompt=prompt,
            full_prompt=full_prompt,
            context=context,
            paragraphs=ranked_paragraphs,
            reasoning=reasoning,
        )
        chat.history.add_entry(history_entry)
        db.add_history_entry(
            chat.id, user_id, history_entry, "", paragraph_ids
        )
        return ranked_paragraphs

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
            text = ""
            buffer = []
            for token in self.model.generate(tokens, reset=True):
                if token == self.model.token_eos():
                    ranked_paragraphs = self.append_history(
                        db,
                        chat,
                        user_id,
                        text,
                        prompts[0],
                        i,
                        context,
                        paragraphs,
                        paragraph_ids,
                        query_scores,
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
                    text += chunk
                    buffer = []
                    yield chunk
                except UnicodeError:
                    # Multi-token UTF-8 character detected
                    # It is added to buffer and decoded with the next chunk
                    pass

    @classmethod
    def config_name(cls) -> str:
        return "llamacpp"

    @classmethod
    def _validate_param(cls, param: Parameter) -> bool:
        return True

    @classmethod
    def _model_configuration_func(cls) -> Callable:
        def __LLM_stub(
            n_gpu_layers: Optional[int] = 0,
        ):
            """
            Initializes model parameters.

            Parameters
            ----------
            n_gpu_layers : Optional[int]
                Number of model layers to be offloaded to GPU
            """
            ...

        return __LLM_stub

    @classmethod
    def _config_params(cls) -> Iterable[config.Parameter]:
        init_params = cls._config_params_from_func(cls.__init__)
        llm_params = cls._config_params_from_func(
            cls._model_configuration_func()
        )
        params = [*llm_params]

        if cls.config_name() != "llamacpp":
            for param in params:
                param.help = None

            params.extend([p for p in init_params if p.name == "model_path"])

        return params
