# Copyright (c) 2026 Antmicro <www.antmicro.com>
#
# SPDX-License-Identifier: Apache-2.0


"""Module with OpenAIChat class connecting to OpenAI-compliant server."""


from typing import AsyncIterator, Callable, Iterable, Optional, Union

import tiktoken
from openai import (
    APIConnectionError,
    AsyncOpenAI,
    AsyncStream,
    BadRequestError,
)
from openai.types.chat import ChatCompletionChunk
from openai.types.chat.chat_completion_chunk import Choice, ChoiceDelta

from llm_document_analysis import config
from llm_document_analysis.chat.llms.base import ChatModel
from llm_document_analysis.chat.llms.model_registry import register_model
from llm_document_analysis.chat.llms.utils.long_prompt_handlers.chat_completions import (  # noqa: E501
    ChatCompletionsHandler,
)
from llm_document_analysis.chat.llms.utils.prompts import (
    CONTEXT,
    MISTRAL_CHAT_TEMPLATE,
)
from llm_document_analysis.utils.logger import Logger

CONNECTION_ERROR = "ERROR: Failed to connect to the model"
UNEXPECTED_ERROR = "ERROR: An unexpected error occurred during LLM inference"


@register_model("openai")
class OpenAIChat(ChatModel, config.Configurable):
    """Class handling communication with any OpenAI-compliant server."""

    def __init__(
        self,
        model: str,
        server: str,
        port: int,
        protocol: str = "http",
        api_key: Optional[str] = None,
    ):
        """
        Set up basic information required to connect to the server.

        Parameters
        ----------
        model : str
            Name of the model on the server side.
        server : str
            Either domain name of the server or its IP address.
        port : int
            Network port to connect to a server.
        protocol : str
            Connection protocol of a application layer to connect to a server.
            Either http or https. By default, http.
        api_key : Optional[str]
            API key to allow for an authentication of a client.
            Some server allow usage by not authenticated users.
        """
        super().__init__(
            model_path=None,
            chat_template=MISTRAL_CHAT_TEMPLATE,
            tokens={
                "bop_token": "",
                "eop_token": "",
                "eos_token": "",
                **CONTEXT,
            },
            max_len=8192,
            max_response_len=4096,
            long_prompt_handler_type=ChatCompletionsHandler,
        )
        self.model_prepared = False
        self.client = None
        self.server = f"{protocol}://{server}:{port}/v1"
        self.model = model
        self.api_key = api_key
        self.tokenizer = tiktoken.get_encoding("o200k_base")
        self.streaming = True

    async def _generate(
        self,
        prompt: str,
        stream: bool = False,
        _retry: int = 0,
        **kwargs,
    ) -> Union[str, AsyncIterator[ChatCompletionChunk]]:
        messages = self.long_prompt_handler._convert_history_to_messages(
            kwargs.get("history", [])
        )
        messages.append({"role": "user", "content": prompt})

        try:
            response = await self.client.chat.completions.create(
                model=self.model,
                messages=messages,
                stream=stream,
                temperature=kwargs.get("temperature"),
            )
        except BadRequestError:
            response = await self.long_prompt_handler.summarize_and_retry(
                prompt=prompt,
                messages=messages,
                stream=stream,
                _retry=_retry,
                **kwargs,
            )
        except APIConnectionError as e:
            Logger.error(f"OpenAI CONNECTION error: {e.__cause__}")
            return CONNECTION_ERROR
        except Exception as e:
            Logger.error(f"OpenAI unexpected error: {e}")
            return UNEXPECTED_ERROR

        if stream:
            return self._safe_stream(response)
        return response.choices[0].message.content

    async def _safe_stream(
        self, stream: AsyncStream[ChatCompletionChunk]
    ) -> AsyncIterator[ChatCompletionChunk]:
        """
        Iterates over a response stream, converting errors raised during
        iteration into a chunk containing an error message.

        Parameters
        ----------
        stream : AsyncStream[ChatCompletionChunk]
            Stream of response chunks

        Yields
        ------
        ChatCompletionChunk
            Response chunk or chunk containing an error message
        """
        try:
            async for chunk in stream:
                yield chunk
        except APIConnectionError as e:
            Logger.error(f"OpenAI CONNECTION error: {e.__cause__}")
            yield self._error_chunk(CONNECTION_ERROR)
        except Exception as e:
            Logger.error(f"OpenAI unexpected error: {e}")
            yield self._error_chunk(UNEXPECTED_ERROR)

    @staticmethod
    def _error_chunk(message: str) -> ChatCompletionChunk:
        """
        Creates a stream chunk containing an error message.

        Parameters
        ----------
        message : str
            Error message to be included in the chunk

        Returns
        -------
        ChatCompletionChunk
            Chunk with the error message as its content
        """
        return ChatCompletionChunk(
            id="error",
            choices=[
                Choice(
                    delta=ChoiceDelta(content=message),
                    finish_reason="stop",
                    index=0,
                )
            ],
            created=0,
            model="",
            object="chat.completion.chunk",
        )

    def prepare_model(self):
        """Prepare the session."""
        self.client = AsyncOpenAI(
            base_url=self.server,
            api_key=self.api_key if self.api_key else "placeholder",
        )
        self.prepare_handler()
        self.model_prepared = True

    def switch_model(self, model: str):
        """
        Switches the model to another model available at the endpoint.

        Parameters
        ----------
        model : str
            Name of the model on the server side.
        """
        self.model = model

    async def get_models(self) -> list[str]:
        """
        Gets a list of models available at the endpoint.
        The model selected by default is always the first entry.

        Returns
        -------
        list[str]
            List of model names
        """
        try:
            models_list = await self.client.models.list()
        except APIConnectionError as e:
            Logger.error(f"OpenAI CONNECTION error: {e.__cause__}")
            return []

        models = [model.id for model in models_list.data]
        models.remove(self.model)
        models.insert(0, self.model)

        return models

    @classmethod
    def config_name(cls) -> str:
        return "openai"

    @classmethod
    def _validate_param(cls, param: config.Parameter) -> bool:
        return True

    @classmethod
    def _model_configuration_func(cls) -> Callable:
        return cls.__init__

    @classmethod
    def _config_params(cls) -> Iterable[config.Parameter]:
        params = cls._config_params_from_func(cls._model_configuration_func())
        params = [param for param in params if param.name != "self"]

        if cls.config_name() != "openai":
            for param in params:
                param.help = None

        return params
