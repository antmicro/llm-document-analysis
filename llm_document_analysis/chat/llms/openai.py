# Copyright (c) 2026 Antmicro <www.antmicro.com>
#
# SPDX-License-Identifier: Apache-2.0


"""Module with OpenAIChat class connecting to OpenAI-compliant server."""


import json
from enum import Enum
from typing import Callable, Iterable, Optional

import requests
from typing_extensions import override

from llm_document_analysis import config
from llm_document_analysis.chat.history import History, HistoryEntry
from llm_document_analysis.chat.llms.base import ChatModel
from llm_document_analysis.chat.llms.model_registry import register_model
from llm_document_analysis.chat.llms.utils.long_prompt_handlers.summarize_history import (  # noqa: E501
    SummarizeHistory,
)
from llm_document_analysis.chat.llms.utils.prompts import MISTRAL_CHAT_TEMPLATE
from llm_document_analysis.utils.logger import Logger


class ModelResponseMissing(Exception):
    """Exception raised if a model did not respond to a prompt."""


class IncorrectConnectionProtocol(Exception):
    """
    Exception raised if there was an attempt to use an incorrect
    protocol for a server connection.
    """


class TokensNotSupported(Exception):
    """Exception raised if a model is requested to operate on tokens."""


class MissingPrompt(Exception):
    """Exception raised if one or more prompts are empty or missing."""


class InvalidPortNumber(Exception):
    """
    Exception raised if a port number is outside of the range [1, 65_536].
    """


class OpenAITokenizer:
    """Tokenizer for an OpenAI supporting client."""

    def encode(self, x: list[str], *args, **kwargs) -> list[str]:
        return x

    def decode(self, x: list[str], *args, **kwargs) -> list[str]:
        return x


class Role(Enum):
    """
    Hierarchical roles with different levels of authority,
    according to OpenAI API specification.
    """

    PLATFORM = "platform"
    DEVELOPER = "developer"
    USER = "user"
    ASSISTANT = "assistant"
    NO_AUTHORITY = ""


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
        timeout: float = 1800,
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
        timeout : float
            Number of seconds, after which an HTTP request is dropped.

        Raises
        ------
        IncorrectConnectionProtocol
            Raised if any protocol different than HTTP or HTTPS was used.
        """
        super().__init__(
            model_path=None,
            chat_template=MISTRAL_CHAT_TEMPLATE,
            tokens={"bop_token": "", "eop_token": "", "eos_token": ""},
            max_len=8192,
            max_response_len=4096,
            long_prompt_handler_type=SummarizeHistory,
            tokenizer=OpenAITokenizer(),
        )
        self.long_prompt_handler = self.long_prompt_handler_type(self)

        protocol = protocol.lower()
        if not protocol.startswith("http"):
            raise IncorrectConnectionProtocol(
                f"Cannot connect with the protocol {protocol!r}."
                "Use either http or https."
            )

        if not isinstance(port, int) or port < 1 or port > 2**16:
            raise InvalidPortNumber(
                f"Port number {port} is invalid. "
                "Use a number from 1 to 65'536."
            )

        self.model_prepared = False
        self.session = None
        self.history = History()
        self.server = f"{protocol}://{server}:{port}/v1/chat/completions"
        self.model = model
        self.api_key = api_key
        self.timeout = timeout

    @staticmethod
    def _to_openai_history(history: History) -> list[dict[str, str]]:
        """
        Convert history to format required by OpenAI prompts.

        Parameters
        ----------
        history : History
            Chat history with prompts and responses.

        Returns
        -------
        list[dict[str, str]]
            List of dictionaries containing roles and messages of chat
            participants.
        """
        openai_history = []
        for _history_entry in history:
            openai_history.append(
                {
                    "content": _history_entry.prompt,
                    "role": Role.USER.value,
                }
            )

            if not _history_entry.response:
                break

            openai_history.append(
                {
                    "content": _history_entry.response,
                    "role": Role.ASSISTANT.value,
                }
            )

        return openai_history

    def _generate(
        self,
        prompt: str,
        stream: bool = False,
        temperature: Optional[int] = None,
    ) -> str:
        if stream:
            Logger.warning("Streaming is not supported in OpenAI chat mode")

        entry = HistoryEntry(prompt=prompt, response="")
        self.history.add_entry(entry)

        data = {
            "model": self.model,
            "messages": OpenAIChat._to_openai_history(self.history),
            "stream": False,
        }
        Logger.debug("The following data will be sent: %s", data)

        headers = (
            {"Authorization": f"Bearer {self.api_key}"} if self.api_key else {}
        )
        response = self.session.post(
            url=self.server,
            json=data,
            headers=headers,
            timeout=self.timeout,
        )
        Logger.info("An HTTP request was sent to: %s", self.server)

        if response.status_code != 200:
            reason: str = json.loads(response.text)["error"]
            raise ModelResponseMissing(
                "The response returned non-successful return code: "
                f"{response.status_code}. \nReason: {response.reason} "
                f"due to {reason}"
            )

        Logger.info("An HTTP response was received from: %s", self.server)
        Logger.debug(
            "The OpenAI client received a response from the server.\n"
            "Status code: %i\n"
            "JSON content: %s",
            response.status_code,
            str(response.text),
        )

        json_response = response.json()
        if (
            "choices" not in json_response
            or "message" not in json_response["choices"][0]
            or "content" not in json_response["choices"][0]["message"]
        ):
            raise ModelResponseMissing(
                f"The {self.model} model failed to deliver response "
                f"to the prompt.\n "
                f"The address of the OpenAI server: {self.server}"
            )

        response = json_response["choices"][0]["message"]["content"]
        self.history.last().response = response
        return response

    @override
    def prepare_model(self):
        """Prepare the session."""
        self.session = requests.Session()
        self.model_prepared = True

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
