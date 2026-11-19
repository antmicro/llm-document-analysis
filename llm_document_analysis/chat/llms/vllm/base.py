# Copyright (c) 2026 Antmicro <www.antmicro.com>
#
# SPDX-License-Identifier: Apache-2.0


"""
Module with wrapper for vLLM models.
"""

import asyncio
from typing import Callable, Dict, Iterable, Optional, Type

from llm_document_analysis import config
from llm_document_analysis.chat.llms.base import ChatModel
from llm_document_analysis.chat.llms.utils.long_prompt_handlers.base import (
    LongPromptHandler,
)
from llm_document_analysis.chat.llms.utils.long_prompt_handlers.single_prompt import (  # noqa: E501
    SinglePromptHandler,
)
from llm_document_analysis.config import Parameter
from llm_document_analysis.utils.logger import Logger, disable_tqdm


class VLLMModel(ChatModel):
    """
    Wrapper for vLLM models.
    """

    def __init__(
        self,
        model_path: str,
        chat_template: str,
        tokens: Dict[str, str],
        max_len: int,
        max_response_len: int,
        long_prompt_handler_type: Optional[
            Type[LongPromptHandler]
        ] = SinglePromptHandler,
        disable_logging: bool = False,
        model_config: Optional[Dict] = None,
        sampling_config: Optional[Dict] = None,
        use_tqdm: bool = False,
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
        long_prompt_handler_type : Optional[Type[LongPromptHandler]]
            Type of long prompts handler
        disable_logging : bool
            Disable logging from third-party dependencies
        model_config : Optional[Dict]
            Model configuration
        sampling_config : Optional[Dict]
            Sampling configuration
        use_tqdm : bool
            Whether to use tqdm
        """
        from vllm import SamplingParams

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
        self.sampling_params = SamplingParams(
            **{
                "temperature": 0.8,
                "top_p": 0.95,
                "n": 1,
                **self.sampling_config,
                "max_tokens": max_response_len,
            },
        )
        Logger.debug(self.sampling_params)
        self.use_tqdm = use_tqdm

        self.lock = asyncio.Lock()

    def prepare_model(self):
        from vllm import LLM

        if self.disable_logging:
            console_status = disable_tqdm()
            console_status.__enter__()

        self.model = LLM(
            model=str(self.model_path),
            max_model_len=self.max_len,
            disable_log_stats=self.disable_logging,
            **self.model_config,
        )
        self.tokenizer = self.model.get_tokenizer()
        self.prepare_handler()
        self.model_prepared = True

        if self.disable_logging:
            console_status.__exit__(None, None, None)

    def unload(self):
        self._ensure_unload()

        from vllm.distributed.parallel_state import destroy_model_parallel

        destroy_model_parallel()
        super().unload()

    async def _generate(
        self,
        prompt: str,
        stream: bool = False,
        **kwargs,
    ) -> str:
        async with self.lock:
            return await asyncio.to_thread(
                self._generate_sync, prompt, **kwargs
            )

    def _generate_sync(
        self, prompt: str, stream: bool = False, **kwargs
    ) -> str:
        if stream:
            Logger.warning("Streaming is not supported in vLLM inference")
        sampling_params = self.sampling_params
        if "temperature" in kwargs:
            sampling_params["temperature"] = kwargs.get("temperature")

        response = self.model.generate(
            prompt,
            sampling_params=sampling_params,
            use_tqdm=self.use_tqdm or not self.disable_logging,
        )

        return response[0].outputs[0].text

    @classmethod
    def config_name(cls) -> str:
        return "vllm"

    @classmethod
    def _validate_param(cls, param: Parameter) -> bool:
        return True

    @classmethod
    def _model_configuration_func(cls) -> Callable:
        def __LLM_stub(
            tokenizer: Optional[str] = None,
            tokenizer_mode: str = "auto",
            trust_remote_code: bool = False,
            tensor_parallel_size: int = 1,
            dtype: str = "auto",
            quantization: Optional[str] = None,
            revision: Optional[str] = None,
            tokenizer_revision: Optional[str] = None,
            seed: int = 0,
            gpu_memory_utilization: float = 0.9,
            swap_space: int = 4,
            enforce_eager: bool = False,
            max_seq_len_to_capture: int = 8192,
            disable_custom_all_reduce: bool = False,
        ):
            """
            An LLM for generating texts from given prompts and sampling parameters.

            This class includes a tokenizer, a language model (possibly distributed
            across multiple GPUs), and GPU memory space allocated for intermediate
            states (aka KV cache). Given a batch of prompts and sampling parameters,
            this class generates texts from the model, using an intelligent batching
            mechanism and efficient memory management.

            NOTE: This class is intended to be used for offline inference. For online
            serving, use the `AsyncLLMEngine` class instead.
            NOTE: For the comprehensive list of arguments, see `EngineArgs`.

            Args:
                tokenizer: The name or path of a HuggingFace Transformers tokenizer.
                tokenizer_mode: The tokenizer mode. "auto" will use the fast tokenizer
                    if available, and "slow" will always use the slow tokenizer.
                trust_remote_code: Trust remote code (e.g., from HuggingFace) when
                    downloading the model and tokenizer.
                tensor_parallel_size: The number of GPUs to use for distributed
                    execution with tensor parallelism.
                dtype: The data type for the model weights and activations. Currently,
                    we support `float32`, `float16`, and `bfloat16`. If `auto`, we use
                    the `torch_dtype` attribute specified in the model config file.
                    However, if the `torch_dtype` in the config is `float32`, we will
                    use `float16` instead.
                quantization: The method used to quantize the model weights. Currently,
                    we support "awq", "gptq" and "squeezellm". If None, we first check
                    the `quantization_config` attribute in the model config file. If
                    that is None, we assume the model weights are not quantized and use
                    `dtype` to determine the data type of the weights.
                revision: The specific model version to use. It can be a branch name,
                    a tag name, or a commit id.
                tokenizer_revision: The specific tokenizer version to use. It can be a
                    branch name, a tag name, or a commit id.
                seed: The seed to initialize the random number generator for sampling.
                gpu_memory_utilization: The ratio (between 0 and 1) of GPU memory to
                    reserve for the model weights, activations, and KV cache. Higher
                    values will increase the KV cache size and thus improve the model's
                    throughput. However, if the value is too high, it may cause out-of-
                    memory (OOM) errors.
                swap_space: The size (GiB) of CPU memory per GPU to use as swap space.
                    This can be used for temporarily storing the states of the requests
                    when their `best_of` sampling parameters are larger than 1. If all
                    requests will have `best_of=1`, you can safely set this to 0.
                    Otherwise, too small values may cause out-of-memory (OOM) errors.
                enforce_eager: Whether to enforce eager execution. If True, we will
                    disable CUDA graph and always execute the model in eager mode.
                    If False, we will use CUDA graph and eager execution in hybrid.
                max_context_len_to_capture: Maximum context len covered by CUDA graphs.
                    When a sequence has context length larger than this, we fall back
                    to eager mode.
                disable_custom_all_reduce: See ParallelConfig
            """  # noqa: E501
            ...

        return __LLM_stub

    @classmethod
    def _config_params(cls) -> Iterable[config.Parameter]:
        init_params = cls._config_params_from_func(cls.__init__)
        llm_params = cls._config_params_from_func(
            cls._model_configuration_func()
        )
        params = [*llm_params]

        if cls.config_name() != "vllm":
            for param in params:
                param.help = None

            params.extend([p for p in init_params if p.name == "model_path"])

        return params
