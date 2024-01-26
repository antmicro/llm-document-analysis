# Copyright (c) 2026 Antmicro <www.antmicro.com>
#
# SPDX-License-Identifier: Apache-2.0


"""
Module for testing `SummarizeHistory`.
"""

import types
from typing import List, Optional, Tuple
from unittest.mock import Mock, patch

import pytest

from llm_document_analysis.chat.llms.base import LongPromptHandlerError
from llm_document_analysis.chat.llms.utils.long_prompt_handlers.summarize_history import (  # noqa E501
    SummarizeHistory,
)


class TestSummarizeHistory:
    """
    Class for testing `SummarizeHistory`.
    """

    def get_valid_samples(
        self, max_len: int, max_response_len: int
    ) -> List[List[int]]:
        """
        Generates list of tokenized requests that fit into length requirements.

        Parameters
        ----------
        max_len : int
            Max number of token that model can process (including response)
        max_response_len : int
            Max number of token for response

        Returns
        -------
        List[List[int]]
            A generated list of tokenized requests
        """
        return map(
            lambda x: [0] * x,
            [
                1,
                (max_len - max_response_len - 1),
                (max_len - max_response_len) // 2 - 1,
            ],
        )

    def get_invalid_samples(self, max_len: int, max_response_len: int):
        """
        Generates list of tokenized requests that do not fit into length
        requirements.

        Parameters
        ----------
        max_len : int
            Max number of token that model can process (including response)
        max_response_len : int
            Max number of token for response

        Returns
        -------
        List[List[int]]
            A generated list of tokenized requests
        """
        return map(
            lambda x: [0] * x,
            [
                max_len,
                max_len - max_response_len,
                max_len - max_response_len + 1,
            ],
        )

    def get_tokenized(
        self, max_len: int, max_response_len: int, input: List[int]
    ) -> Optional[List[int]]:
        """
        Generates tokens mocking the model and tokenizer.

        Parameters
        ----------
        max_len : int
            Max number of token that model can process (including response)
        max_response_len : int
            Max number of token for response
        input : List[int]
            Tokens to mock

        Returns
        -------
        Optional[List[int]]
            List of generated tokens.
        """
        tokenizer = Mock()
        tokenizer.encode.return_value = input

        chat_model = Mock()
        chat_model.max_len = max_len
        chat_model.max_response_len = max_response_len
        chat_model.tokenizer = tokenizer

        summarize_history = SummarizeHistory(chat_model, "")
        return summarize_history._tokenize()

    def setup_handle(
        self,
        max_len: int = 1024,
        max_response_len: int = 512,
        valid: bool = True,
    ):
        """
        Sets up self.chat_model with max_len and max_response_len
        and corresponding tokens.

        Parameters
        ----------
        max_len : int
            Max number of token that model can process (including response)
        max_response_len : int
            Max number of token for response
        valid : bool
            Whether generated tokens should be valid
        """
        if valid:
            self.samples = self.get_valid_samples(max_len, max_response_len)
        else:
            self.samples = self.get_invalid_samples(max_len, max_response_len)
        self.chat_model = Mock()
        self.chat_model.max_len = max_len
        self.chat_model.max_response_len = max_response_len
        self.chat_model.tokenizer = Mock()
        self.chat_model.prompt_formatter.format.return_value = "structure"

    def test_init_valid(self):
        """Tests initialization when model has a tokenizer."""
        chat_model = Mock()
        chat_model.tokenizer = Mock()
        _ = SummarizeHistory(chat_model)

    def test_init_invalid(self):
        """
        Tests initialization when model does not have a tokenizer.

        Expects an Exception to be raised
        """
        chat_model = Mock()
        chat_model.tokenizer = None
        with pytest.raises(LongPromptHandlerError):
            _ = SummarizeHistory(chat_model)

    def test_handle_short(self):
        """Tests `handle` method when length of tokens is valid."""
        self.setup_handle()
        for sample in self.samples:
            self.chat_model.tokenizer.encode.return_value = sample

            with patch.object(SummarizeHistory, "_handle") as mock__handle:
                summarize_history = SummarizeHistory(self.chat_model)
                structure, summarized = summarize_history.handle(None)
                assert structure == "structure"
                assert not summarized
                mock__handle.assert_not_called()

    def test_handle_long(self):
        """Tests `handle` method when length of tokens is invalid."""
        self.setup_handle(valid=False)
        for sample in self.samples:
            self.chat_model.tokenizer.encode.return_value = sample

            with patch.object(
                SummarizeHistory,
                "_handle",
                return_value=("summarized_prompt", "summary"),
            ) as mock__handle:
                summarize_history = SummarizeHistory(self.chat_model)
                structure, summarized = summarize_history.handle(None)
                assert structure == "summarized_prompt"
                assert summarized == "summary"
                mock__handle.assert_called()

    @pytest.mark.parametrize(
        "max_len, max_response_len",
        [
            (1024, 256),
            (2048, 512),
            (8192, 2048),
        ],
    )
    def test__tokenize_valid(self, max_len: int, max_response_len: int):
        """
        Tests `_tokenize` method when generating tokens of valid length.

        Asserts that summary is returned

        Parameters
        ----------
        max_len : int
            Max number of token that model can process (including response)
        max_response_len : int
            Max number of token for response
        """
        samples = self.get_valid_samples(max_len, max_response_len)
        for sample in samples:
            summarized = self.get_tokenized(max_len, max_response_len, sample)
            assert summarized, "Expected summarize history to return tokens"

    @pytest.mark.parametrize(
        "max_len, max_response_len",
        [
            (1024, 256),
            (2048, 512),
            (8192, 2048),
        ],
    )
    def test__tokenize_invalid(self, max_len, max_response_len):
        """
        Tests `_tokenize` method when generating tokens of invalid length.

        Asserts that summary is not returned

        Parameters
        ----------
        max_len : int
            Max number of token that model can process (including response)
        max_response_len : int
            Max number of token for response
        """
        samples = self.get_invalid_samples(max_len, max_response_len)
        for sample in samples:
            summarized = self.get_tokenized(max_len, max_response_len, sample)
            assert not summarized, "Expected summarize history to return None"

    @pytest.mark.timeout(5)
    @pytest.mark.parametrize(
        "decay,max_len,max_response_len,input_length_fraction,parts",
        [
            (0.9, 2048, 512, (0.1, 0.1, 0.1, 0.1, 0.1), 5),
            (0.5, 2048, 512, (0.25, 0.25, 0.25, 0.25, 0.25), 5),
            (0.2, 2048, 512, (0.4, 0.4, 0.4, 0.4, 0.4), 5),
            (0.2, 2048, 512, (0.4, 0.8, 0.4, 0.4, 0.4), 5),
            (0.2, 2048, 512, (0.4, 0.0, 0.0, 0.0, 0.0), 5),
            (0.2, 2048, 512, (1.0, 0.2, 0.2, 0.2, 0.2), 5),
        ],
    )
    def test__handle(
        self,
        decay: float,
        max_len: int,
        max_response_len: int,
        input_length_fraction: Tuple[int],
        parts: int,
    ):
        """
        Tests `_handle` method with different input parameters and reduction
        rate of the model during summarization.

        Parameters
        ----------
        decay : float
            Reduction rate by which mocked model reduces chat
        max_len : int
            Max number of token that model can process (including response)
        max_response_len : int
            Max number of token for response
        input_length_fraction : Tuple[int]
            For each parameter history/historical_context/context/instructions
            it is a fraction of a max_len, which is used to create a string
            of `length = fraction * max_len`- an element of a parameter
        parts : int
            Number of parts to split history/historical_context/context/
            instructions
        """

        def _tokenize(self, *args, **kwargs):
            answer = list(args)
            for kwarg in kwargs.values():
                if kwarg:
                    answer.extend(kwarg)
            answer = "".join(answer)
            if len(answer) < self.max_len - self.max_response_len:
                print(answer)
                return answer
            return None

        def get_parts(i):
            if input_length_fraction[i] == 0.0:
                return None
            return [
                "*" * int(max_len * input_length_fraction[i] / parts)
                for _ in range(parts)
            ]

        # Create parameters
        prompt = "*" * int(max_len * input_length_fraction[0])
        history = get_parts(1)
        historical_context = get_parts(2)
        context = get_parts(3)
        instructions = get_parts(4)

        # Mock chat summarization
        chat_model = Mock()
        chat_model._generate.side_effect = lambda input: [
            i[: int(len(i) * decay)] for i in input
        ]

        # Initialize SummarizeHistory
        summarize_history = SummarizeHistory(chat_model, "")
        summarize_history.max_len = max_len
        summarize_history.max_response_len = max_response_len
        summarize_history._tokenize = types.MethodType(
            _tokenize, summarize_history
        )

        summarize_history._handle(
            prompt=prompt,
            history=history,
            historical_context=historical_context,
            context=context,
            instructions=instructions,
        )
