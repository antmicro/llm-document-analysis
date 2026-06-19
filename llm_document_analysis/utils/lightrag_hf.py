# Copyright (c) 2026 Antmicro <www.antmicro.com>
#
# SPDX-License-Identifier: Apache-2.0


"""
Module containing utility functions loading models for LightRAG.
Source: https://github.com/HKUDS/LightRAG/blob/main/lightrag/llm/hf.py
Extended to include quantization.
"""

import copy
import os
from functools import lru_cache

import torch
from tenacity import (
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
)

from llm_document_analysis.utils.logger import Logger

os.environ["TOKENIZERS_PARALLELISM"] = "false"


@lru_cache(maxsize=1)
def initialize_hf_model(model_name):
    """
    Initializes tokenizer and LLM for LightRAG.
    Extended to include quantization.
    """
    hf_tokenizer = AutoTokenizer.from_pretrained(
        model_name, device_map="cpu", trust_remote_code=True
    )
    quantization_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
    )
    hf_model = AutoModelForCausalLM.from_pretrained(
        model_name,
        quantization_config=quantization_config,
        device_map="auto",
        trust_remote_code=True,
    )
    if hf_tokenizer.pad_token is None:
        hf_tokenizer.pad_token = hf_tokenizer.eos_token

    return hf_model, hf_tokenizer


try:
    from lightrag.exceptions import (
        APIConnectionError,
        APITimeoutError,
        RateLimitError,
    )
except ImportError:
    pass
else:

    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=4, max=10),
        retry=retry_if_exception_type(
            (RateLimitError, APIConnectionError, APITimeoutError)
        ),
    )
    async def hf_model_if_cache(
        model,
        prompt,
        system_prompt=None,
        history_messages=[],
        enable_cot: bool = False,
        **kwargs,
    ) -> str:
        """
        Source: https://github.com/HKUDS/LightRAG/blob/main/lightrag/llm/hf.py.
        """
        model_name = model
        hf_model, hf_tokenizer = initialize_hf_model(model_name)
        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.extend(history_messages)
        messages.append({"role": "user", "content": prompt})
        kwargs.pop("hashing_kv", None)
        input_prompt = ""
        try:
            input_prompt = hf_tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
        except Exception as e:
            Logger.debug(f"LightRAG exception occurred: {e}")
            try:
                ori_message = copy.deepcopy(messages)
                if messages[0]["role"] == "system":
                    messages[1]["content"] = (
                        f"<system>{messages[0]['content']}"
                        f"</system>\n{messages[1]['content']}"
                    )
                    messages = messages[1:]
                    input_prompt = hf_tokenizer.apply_chat_template(
                        messages, tokenize=False, add_generation_prompt=True
                    )
            except Exception as e:
                Logger.debug(f"LightRAG exception occurred: {e}")
                len_message = len(ori_message)
                for msgid in range(len_message):
                    input_prompt = f"""{input_prompt}
                        <{ori_message[msgid]['role']}>
                        {ori_message[msgid]['content']}
                        </{ori_message[msgid]['role']}>\n
                    """

        input_ids = hf_tokenizer(
            input_prompt, return_tensors="pt", padding=True, truncation=True
        )
        inputs = {k: v.to(hf_model.device) for k, v in input_ids.items()}
        output = hf_model.generate(
            **inputs,
            max_new_tokens=512,
            num_return_sequences=1,
            early_stopping=True,
        )
        response_text = hf_tokenizer.decode(
            output[0][len(inputs["input_ids"][0]) :], skip_special_tokens=True
        )

        return response_text


async def hf_model_complete(
    prompt,
    system_prompt=None,
    history_messages=[],
    keyword_extraction=False,
    enable_cot: bool = False,
    **kwargs,
) -> str:
    """
    Source: https://github.com/HKUDS/LightRAG/blob/main/lightrag/llm/hf.py.
    """
    kwargs.pop("keyword_extraction", None)
    model_name = kwargs["hashing_kv"].global_config["llm_model_name"]
    result = await hf_model_if_cache(
        model_name,
        prompt,
        system_prompt=system_prompt,
        history_messages=history_messages,
        enable_cot=enable_cot,
        **kwargs,
    )
    return result
