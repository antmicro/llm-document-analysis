# Copyright (c) 2026 Antmicro <www.antmicro.com>
#
# SPDX-License-Identifier: Apache-2.0


"""
Module with abstract class definition for LLM models.
"""

from __future__ import annotations

import gc
from abc import ABC, abstractmethod
from typing import (
    TYPE_CHECKING,
    Any,
    Dict,
    Generator,
    Iterable,
    List,
    Optional,
    Tuple,
    Type,
    TypeVar,
    Union,
)

from llm_document_analysis import config
from llm_document_analysis.chat.history import HistoryEntry
from llm_document_analysis.chat.llms.utils.prompt_formatter import (
    PromptFormatter,
)
from llm_document_analysis.chat.llms.utils.tokenizers.base import Tokenizer
from llm_document_analysis.retrieval.storage.entry import UserId
from llm_document_analysis.utils.logger import Logger
from llm_document_analysis.utils.resource_manager import URI

if TYPE_CHECKING:
    from llm_document_analysis.chat.chat import Chat
    from llm_document_analysis.db import Database
    from llm_document_analysis.extract.formats import SourcedParagraph

ModelInputType = TypeVar("ModelInputType")


class ChatModel(config.Configurable, ABC):
    """
    Abstract class representing model LLM for chatting.
    """

    def __init__(
        self,
        model_path: Union[URI, List[str]],
        chat_template: str,
        tokens: Dict[str, str],
        max_len: int,
        max_response_len: int,
        long_prompt_handler_type: Optional[
            Type[ChatModel.LongPromptHandler]
        ] = None,
        tokenizer: Optional[Tokenizer] = None,
        disable_logging: bool = False,
    ):
        """
        Initializes model parameters.

        Parameters
        ----------
        model_path : Union[URI, List[str]]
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
        tokenizer : Optional[Tokenizer]
            Tokenizer for given model, can be set later when model is prepared,
            required for `ensure_max_length` method
        disable_logging : bool
            Disable logging from third-party dependencies
        """
        assert (
            max_len > max_response_len
        ), "`max_len` contains request and response length and has to be grated than `max_response_len`"  # noqa: E501
        self.model_path = model_path
        self.model = None

        self.chat_template = chat_template
        self.tokens = tokens

        self.max_len = max_len
        self.max_response_len = max_response_len

        self.prompt_formatter = PromptFormatter(chat_template, tokens)

        self.tokenizer = tokenizer

        self.long_prompt_handler_type = long_prompt_handler_type
        self.long_prompt_handler: Optional[ChatModel.LongPromptHandler] = None

        self.disable_logging = disable_logging

        self.streaming = False
        self.vision = False

    def prepare_handler(self):
        """
        Prepare handler for long prompts.
        """
        if self.long_prompt_handler_type:
            self.long_prompt_handler = self.long_prompt_handler_type(self)

    @abstractmethod
    def _generate(
        self,
        input: List[ModelInputType],
        return_tokens: bool = False,
    ) -> Union[List[str], List[List[int]]]:
        """
        Generates answer to given prompt with additional information.

        Parameters
        ----------
        input : List[ModelInputType]
            List of prompt in format compatible with model
        return_tokens : bool
            Whether response should be returned as tokens or text

        Returns
        -------
        Union[List[str], List[List[int]]]
            Tuple with response to the answer either in form of tokens or text
            or generator for streaming the response
        """
        ...

    @abstractmethod
    def prepare_model(self):
        """Prepares and initializes the model."""
        ...

    def _ensure_unload(self):
        """Ensures that the model is ready for being unloaded."""
        if not self.model_prepared or not self.model:
            raise RuntimeError("Couldn't unload the uninitialized model")

    def unload(self):
        """Unloads the model."""
        self._ensure_unload()

        del self.model
        self.model = None
        gc.collect()

        import torch

        torch.cuda.empty_cache()

    def create_requests(
        self,
        prompts: List[str],
        instructions: Optional[str] = None,
        context: Optional[List[str]] = None,
        history: Optional[Union[Iterable[HistoryEntry], List[str]]] = None,
        ensure_max_length: bool = True,
        return_tokens: bool = False,
    ) -> Union[
        Tuple[List[str], List[Optional[str]]],
        Tuple[List[List[int]], List[Optional[List[str]]]],
    ]:
        """
        Creates a request for the model.

        Parameters
        ----------
        prompts : List[str]
            Prompt or list of prompts
        instructions : Optional[str]
            Additional instructions for the model
        context : Optional[List[str]]
            Additional information which should be used to generate answer
        history : Optional[Union[Iterable[HistoryEntry], List[str]]]
            Iterator over the history
            or list with previous questions and answers
        ensure_max_length : bool
            Check if request is too long and summarize history to shorten it
        return_tokens : bool
            Whether response should be returned either in form of tokens or
            text

        Returns
        -------
        Union[Tuple[List[str], List[Optional[str]]], Tuple[List[List[int]], List[Optional[List[str]]]]]
            Created requests and optional summaries, either in form of tokens
            or text

        Raises
        ------
        ModelNotPreparedError
            Raised when this function is called on unprepared model
        """  # noqa: E501
        historical_context = None
        if history and not (
            isinstance(history, List) and isinstance(history[0], str)
        ):
            history, historical_context = self.prompt_formatter.parse_history(
                history
            )
        if ensure_max_length and self.long_prompt_handler is None:
            raise LongPromptHandlerError(
                "LongPromptHandler is not prepared, but ensure_max_length is used"  # noqa: E501
            )
        elif ensure_max_length:
            return list(
                zip(
                    *[
                        self.long_prompt_handler.handle(
                            prompt,
                            instructions,
                            context,
                            historical_context,
                            history,
                            return_tokens,
                        )
                        for prompt in prompts
                    ]
                )
            )
        structures = [
            self.prompt_formatter.format(
                prompt, history, historical_context, context, instructions
            )
            for prompt in prompts
        ]
        if return_tokens:
            if self.tokenizer:
                structures = self.tokenizer.encode(structures)
            else:
                structures = self.model.model.tokenize(
                    bytes(structures, encoding="utf-8"),
                    add_bos=False,
                    special=True,
                )
        return [(structure, None) for structure in structures]

    def generate_str_token(
        self,
        prompts: List[str],
        instructions: Optional[str] = None,
        context: Optional[List[str]] = None,
        history: Optional[Union[Iterable[HistoryEntry], List[str]]] = None,
        ensure_max_length: bool = True,
        return_tokens: bool = False,
    ) -> Tuple[List[str], List[Optional[str]], List[Union[str, List[int]]]]:
        """
        Generates answer to given prompt with additional information.

        Parameters
        ----------
        prompts : List[str]
            Prompt or list of prompts
        instructions : Optional[str]
            Additional instructions for the model
        context : Optional[List[str]]
            Additional information which should be used to generate answer
        history : Optional[Union[Iterable[HistoryEntry], List[str]]]
            Iterator over the history
            or list with previous questions and answers
        ensure_max_length : bool
            Check if request is too long and summarize history to shorten it
        return_tokens : bool
            Whether response should be returned either in form of tokens or
            text

        Returns
        -------
        Tuple[List[str], List[Optional[str]], List[Union[str, List[int]]]]
            Tuple with a list of answers to the questions, optional
            summarized histories, and requests either in form of tokens or text

        Raises
        ------
        ModelNotPreparedError
            Raised when this function is called on unprepared model
        """
        if not self.model_prepared:
            raise ModelNotPreparedError(
                "Response cannot be generated on unprepared model"
            )
        Logger.debug(prompts)
        requests, summaries = self.create_requests(
            prompts=prompts,
            instructions=instructions,
            context=context,
            history=history,
            ensure_max_length=ensure_max_length,
            return_tokens=False,
        )
        responses = self._generate(requests, return_tokens)
        return responses, summaries, requests

    def generate(
        self,
        prompts: List[str],
        instructions: Optional[str] = None,
        context: Optional[List[str]] = None,
        history: Optional[Union[Iterable[HistoryEntry], List[str]]] = None,
        ensure_max_length: bool = True,
        streaming: bool = False,
        db: Optional["Database"] = None,
        chat: Optional["Chat"] = None,
        user_id: Optional[UserId] = None,
        paragraphs: Optional[List["SourcedParagraph"]] = None,
        paragraph_ids: Optional[List[int]] = None,
        query_scores: Optional[List[float]] = [],
    ) -> Union[
        Tuple[List[str], List[Optional[str]]], Generator[Any, Any, Any]
    ]:
        """
        Generates answer to given prompt with additional information.

        Parameters
        ----------
        prompts : List[str]
            Prompt or list of prompts
        instructions : Optional[str]
            Additional instructions for the model
        context : Optional[List[str]]
            Additional information which should be used to generate answer
        history : Optional[Union[Iterable[HistoryEntry], List[str]]]
            Iterator over the history
            or list with previous questions and answers
        ensure_max_length : bool
            Check if request is too long and summarize history to shorten it
        streaming : bool
            Whether the response is printed iteratively in chunks
        db : Optional[Database]
            Database used for saving history
        chat : Optional[Chat]
            Chat where the request originated from
        user_id: Optional[UserId]
            User who provided the request
        paragraphs : Optional[List[SourcedParagraph]]
            Additional information in the form of paragraphs
        paragraph_ids : Optional[List[int]]
            IDs of the paragraphs
        query_scores : Optional[List[float]]
            Paragraph scores

        Returns
        -------
        Union[Tuple[List[str], List[Optional[str]]], Generator[Any, Any, Any]]
            Complete response with summarized history
            or generator for response streaming
        """
        if streaming:
            requests, _ = self.create_requests(
                prompts=prompts,
                instructions=instructions,
                context=context,
                history=history,
                ensure_max_length=ensure_max_length,
                return_tokens=False,
            )
            return self._generate_stream(
                input=requests,
                db=db,
                chat=chat,
                user_id=user_id,
                prompts=prompts,
                context=context,
                paragraphs=paragraphs,
                paragraph_ids=paragraph_ids,
                query_scores=query_scores,
            )
        return self.generate_str_token(
            prompts, instructions, context, history, ensure_max_length, False
        )

    def generate_token(
        self,
        prompts: List[str],
        instructions: Optional[str] = None,
        context: Optional[List[str]] = None,
        history: Optional[Union[Iterable[HistoryEntry], List[str]]] = None,
        ensure_max_length: bool = True,
    ) -> Tuple[List[List[int]], List[Optional[List[int]]]]:
        """
        Generates answer to given prompt with additional information.

        Parameters
        ----------
        prompts : List[str]
            Prompt or list of prompts
        instructions : Optional[str]
            Additional instructions for the model
        context : Optional[List[str]]
            Additional information which should be used to generate answer
        history : Optional[Union[Iterable[HistoryEntry], List[str]]]
            Iterator over the history
            or list with previous questions and answers
        ensure_max_length : bool
            Check if request is too long and summarize history to shorten it

        Returns
        -------
        List[List[int]]
            Tokenized response to the question
        List[Optional[List[int]]]
            Optional summarized history in form of tokens
        """
        return self.generate_str_token(
            prompts, instructions, context, history, ensure_max_length, True
        )

    def generate_raw(
        self,
        prompts: List[str],
        return_tokens: bool = False,
    ) -> Union[List[str], List[List[int]]]:
        """
        Generates answer to given prompt with additional information.

        Parameters
        ----------
        prompts : List[str]
            Prompt or list of prompts
        return_tokens : bool
            Whether response should be returned as tokens or text

        Returns
        -------
        Union[List[str], List[List[int]]]
            Tuple with answer to the questions either in form of tokens or text

        Raises
        ------
        ModelNotPreparedError
            Raised when this function is called on unprepared model
        """  # noqa: E501
        if not self.model_prepared:
            raise ModelNotPreparedError(
                "Response cannot be generated on unprepared model"
            )
        Logger.debug(prompts)
        responses = self._generate(prompts, return_tokens)
        return responses

    def call(self, x: List[str]) -> List[str]:
        """Check ChatModel.call documentation."""
        return self.generate(x)[0]

    def get_template(self) -> str:
        """
        Returns the chat template of the model with the actual tokens.

        Returns
        -------
        str
            Chat template associated with the model
        """
        template = self.chat_template

        # Add line breaks
        template = template.replace("\n", "")
        template = template.replace("}}", "}}\n")
        template = template.replace("%}", "%}\n")

        # Add tokens
        for key, item in self.tokens.items():
            if "token" in key:
                template = template.replace(key, item)
            else:
                template += f"\n {key}: \n {item}"

        return template

    class LongPromptHandler(ABC):
        """
        Abstract definition of handler for too long prompts.
        """

        def __init__(
            self,
            model: ChatModel,
        ):
            """
            Creates handler for long prompts.

            Parameters
            ----------
            model : ChatModel
                LLM based model
            """
            self.model = model
            self.prompt_formatter = self.model.prompt_formatter
            self.tokenizer = self.model.tokenizer

        @abstractmethod
        def _handle(
            self,
            prompt: str,
            instructions: Optional[str] = None,
            context: Optional[List[str]] = None,
            historical_context: Optional[List[str]] = None,
            history: Optional[List[str]] = None,
            return_tokens: Optional[bool] = False,
        ) -> Tuple[Union[str, List[str]], Optional[str]]:
            """
            Tokenizes request and shortens the prompt if its length exceeds
            the maximum value.

            Parameters
            ----------
            prompt : str
                Prompt
            instructions : Optional[str]
                Additional instructions for the model
            context : Optional[List[str]]
                Additional information which should be used to generate answer
            historical_context : Optional[List[str]]
                Additional information from previous questions
            history : Optional[List[str]]
                History of previous questions and answers
            return_tokens : Optional[bool]
                Whether response should be returned either in form of tokens or
                text

            Returns
            -------
            Tuple[Union[str, List[str]], Optional[str]]
                Formatted request and, if the conversation was shortened,
                summary
            """
            ...

        def handle(
            self,
            prompt: str,
            instructions: Optional[str] = None,
            context: Optional[List[str]] = None,
            historical_context: Optional[List[str]] = None,
            history: Optional[List[str]] = None,
            return_tokens: Optional[bool] = False,
        ) -> Tuple[Union[str, List[int]], Optional[str]]:
            """
            Tokenizes request and shortens the prompt if its length exceeds
            the maximum value.

            Parameters
            ----------
            prompt : str
                Prompt
            instructions : Optional[str]
                Additional instructions for the model
            context : Optional[List[str]]
                Additional information which should be used to generate answer
            historical_context : Optional[List[str]]
                Additional information from previous questions
            history : Optional[List[str]]
                History of previous questions and answers
            return_tokens : Optional[bool]
                Whether response should be returned either in form of tokens or
                text

            Returns
            -------
            Tuple[Union[str, List[int]], Optional[str]]
                Formatted request and, if the conversation was shortened,
                summary
            """
            structure = self.prompt_formatter.format(
                prompt, history, historical_context, context, instructions
            )
            if self.tokenizer:
                request_tokens = self.tokenizer.encode(structure)
            else:
                request_tokens = self.model.model.tokenize(
                    bytes(structure, encoding="utf-8"),
                    add_bos=False,
                    special=True,
                )

            Logger.debug(f"Length of current request: {len(request_tokens)}")
            if (
                len(request_tokens)
                < self.model.max_len - self.model.max_response_len
            ):
                if return_tokens:
                    return request_tokens, None
                return structure, None

            return self._handle(
                prompt,
                instructions,
                context,
                historical_context,
                history,
                return_tokens,
            )

    @classmethod
    def config_name(cls) -> str:
        return "llm"

    @classmethod
    def _validate_param(cls, param: config.Parameter) -> bool:
        return param.name == "model_path"


class LongPromptHandlerError(Exception):
    """
    Raised when error occurs in LongPromptHandler.
    """


class ModelNotPreparedError(Exception):
    """
    Raised when operation on unprepared model is done.
    """
