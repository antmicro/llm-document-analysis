# Copyright (c) 2026 Antmicro <www.antmicro.com>
#
# SPDX-License-Identifier: Apache-2.0


"""
Module with wrapper for llama-cpp-python models.
"""

import asyncio
from typing import (
    AsyncIterator,
    Callable,
    Dict,
    Iterable,
    List,
    Optional,
    Type,
    Union,
)

from llama_cpp import Llama
from llama_cpp.llama_types import CreateCompletionStreamResponse

from llm_document_analysis import config
from llm_document_analysis.chat.llms.base import ChatModel
from llm_document_analysis.chat.llms.utils.long_prompt_handlers.base import (
    LongPromptHandler,
)
from llm_document_analysis.chat.llms.utils.long_prompt_handlers.chat_completions import (  # noqa: E501
    ChatCompletionsHandler,
)
from llm_document_analysis.config import Parameter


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
            Type[LongPromptHandler]
        ] = ChatCompletionsHandler,
        disable_logging: bool = False,
        model_config: Optional[Dict] = None,
        use_tqdm: bool = False,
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
        long_prompt_handler_type : Optional[Type[LongPromptHandler]]
            Type of long prompts handler
        disable_logging : bool
            Disable logging from third-party dependencies
        model_config : Optional[Dict]
            Model configuration
        use_tqdm : bool
            Whether to use tqdm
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
        self.use_tqdm = use_tqdm
        self.streaming = True
        self.separator = None

        self.lock = asyncio.Lock()

    def prepare_model(self):
        if len(self.model_path) > 2:
            # load chat handler for analyzing images
            from llama_cpp.llama_chat_format import Qwen25VLChatHandler

            chat_handler = Qwen25VLChatHandler.from_pretrained(
                repo_id=self.model_path[0],
                filename=self.model_path[2],
            )
        else:
            chat_handler = None

        if len(self.model_path) > 1:
            # load model from huggingface
            self.model = Llama.from_pretrained(
                repo_id=self.model_path[0],
                filename=self.model_path[1],
                n_ctx=self.max_len,
                chat_handler=chat_handler,
                **self.model_config,
            )
        else:
            # load model from local file
            self.model = Llama(
                model_path=self.model_path[0],
                n_ctx=self.max_len,
                chat_handler=chat_handler,
                **self.model_config,
            )
            self.model_path = self.model_path[0].split("/")

        if self.model_config.get("thinking") is False:
            # disable thinking for chain of thought models
            from llama_cpp import llama_chat_format

            base_chat_handler = (
                self.model.chat_handler
                or self.model._chat_handlers.get(self.model.chat_format)
                or llama_chat_format.get_chat_completion_handler(
                    self.model.chat_format
                )
            )

            def chat_handler_with_kwargs(*args, **kwargs):
                return base_chat_handler(
                    *args, **{"enable_thinking": False, **kwargs}
                )

            self.model.chat_handler = chat_handler_with_kwargs

        self.tokenizer = None
        self.prepare_handler()
        self.model_prepared = True

    async def _generate(
        self,
        prompt: str,
        stream: bool = False,
        _retry: int = 0,
        **kwargs,
    ) -> Union[str, AsyncIterator[CreateCompletionStreamResponse]]:
        messages = self.long_prompt_handler._convert_history_to_messages(
            kwargs.get("history", [])
        )
        messages.append({"role": "user", "content": prompt})
        params = (
            {"temperature": kwargs["temperature"]}
            if "temperature" in kwargs
            else {}
        )

        if stream:
            return self._stream(messages, params)

        try:
            async with self.lock:
                response = await asyncio.to_thread(
                    self.model.create_chat_completion,
                    messages=messages,
                    **params,
                )
        except ValueError:
            # Prompt too long. Called outside the lock,
            # because the handler may call _generate again.
            return self.long_prompt_handler.summarize_and_retry(
                prompt=prompt,
                messages=messages,
                stream=False,
                _retry=_retry,
                **kwargs,
            )
        return response["choices"][0]["message"]["content"]

    async def _stream(
        self, messages: List[Dict], params: Dict
    ) -> AsyncIterator[CreateCompletionStreamResponse]:
        """
        Streams the response, generating each chunk in a separate thread.

        Parameters
        ----------
        messages : List[Dict]
            Chat messages passed to the model
        params : Dict
            Additional generation parameters

        Yields
        ------
        CreateCompletionStreamResponse
            Response chunks
        """
        async with self.lock:
            chunks = self.model.create_chat_completion(
                messages=messages, stream=True, **params
            )
            try:
                while (
                    chunk := await asyncio.to_thread(next, chunks, None)
                ) is not None:
                    yield chunk
            finally:
                chunks.close()

    @classmethod
    def config_name(cls) -> str:
        return "llamacpp"

    @classmethod
    def _validate_param(cls, param: Parameter) -> bool:
        return True

    @classmethod
    def _model_configuration_func(cls) -> Callable:
        def __LLM_stub(
            n_gpu_layers: Optional[int] = -1,
            verbose: Optional[bool] = True,
            thinking: Optional[bool] = True,
        ):
            """
            Initializes model parameters.

            Parameters
            ----------
            n_gpu_layers : Optional[int]
                Number of model layers to be offloaded to GPU
            verbose : Optional[bool]
                Print verbose output to stderr
            thinking : Optional[bool]
                Use chain of thought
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
