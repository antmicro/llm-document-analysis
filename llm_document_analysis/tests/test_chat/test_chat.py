# Copyright (c) 2026 Antmicro <www.antmicro.com>
#
# SPDX-License-Identifier: Apache-2.0


"""
Module for testing `chat.py`.
"""

from typing import List
from unittest.mock import Mock, patch

import numpy as np

from llm_document_analysis.chat.chat import Chat
from llm_document_analysis.extract.formats import SourcedParagraph


class TestChat:
    """Class for testing `Chat`."""

    def setup_method(self, method):
        """Initialize mocks and `Chat`."""
        self.mock_chat_model = Mock()
        self.mock_db = Mock()
        self.mock_chat_model.prepare_model.return_value = None
        self.mock_chat_model.generate.return_value = (
            ["Response"],
            [None],
            [None],
        )
        self.mock_chat_model.generate_raw.return_value = (
            ["Response"],
            [None],
            [None],
        )
        self.mock_db.query.return_value = (
            [
                SourcedParagraph(
                    headings=["ParagraphHeading"],
                    sentences=["ParagraphContent"],
                    source="path",
                    filename="name",
                )
            ],
            np.array([0.8]),
            [1],
        )
        self.mock_db.retriever.score_response.return_value = np.array([0.8])
        self.mock_db.lightrag = False
        self.chat = Chat(self.mock_chat_model)
        self.chat.process = Mock()

    def validate_calls(self, prompts: List[str]):
        """
        Assert calls of mocks and the fact of
        passing prompt to the `ChatModel`.
        """
        assert self.chat.process.call_count == len(
            prompts
        ), f"Expected number of calls: {len(prompts)}"

        calls = self.mock_chat_model.generate.call_args_list
        for prompt, call in zip(prompts, calls):
            args, kwargs = call
            parameter_name = "prompts"
            assert (
                prompt in args[0]
                or parameter_name in kwargs
                and prompt in kwargs[parameter_name]
            ), "Expected to pass a given prompt to a chat model"

    def validate_calls_raw(self, prompts: List[str]):
        """
        Assert calls of mocks and the fact of
        passing the raw prompt to the `ChatModel`.
        """
        assert self.chat.process.call_count == len(
            prompts
        ), f"Expected number of calls: {len(prompts)}"

        calls = self.mock_chat_model.generate_raw.call_args_list
        for prompt, call in zip(prompts, calls):
            args, kwargs = call
            parameter_name = "prompts"
            assert (
                prompt in args[0]
                or parameter_name in kwargs
                and prompt in kwargs[parameter_name]
            ), "Expected to pass a given prompt to a chat model"

    def test_start(self):
        """Tests that `ntlk` is ensured and `ChatModel` is prepared."""
        nltk_func = "llm_document_analysis.chat.chat.ensure_nltk_corpus"
        _chat_func = "llm_document_analysis.chat.chat.Chat._chat"

        with patch(nltk_func) as nltk_func, patch(_chat_func) as _chat_func:
            self.chat.start(self.mock_db)
            nltk_func.assert_called_once()
            self.mock_chat_model.prepare_model.assert_called_once()
            _chat_func.assert_called_once()

    def test_chat(self, prompt_samples: List[str]):
        """
        Tests chatting with predefined prompts.

        Parameters
        ----------
        prompt_samples : List[str]
            Prompts for a model
        """
        console_func = "llm_document_analysis.chat.chat.Chat.print_to_console"

        with patch(console_func):
            self.chat.start(self.mock_db, prompt_samples)

        self.validate_calls(prompt_samples)

    def test_chat_stdin(self, monkeypatch, prompt_samples: List[str]):
        """
        Tests chatting via standard input.

        Parameters
        ----------
        prompt_samples : List[str]
            Prompts for a model
        """
        # Simulate standard input
        prompt_iter = iter(prompt_samples)
        monkeypatch.setattr("builtins.input", lambda msg: next(prompt_iter))

        console_func = "llm_document_analysis.chat.chat.Chat.print_to_console"

        with patch(console_func):
            try:
                self.chat.start(self.mock_db, prompt_samples)
            except RuntimeError as error:
                assert "StopIteration" in str(error), "Expected StopIteration"

        self.validate_calls(prompt_samples)

    def test_chat_raw(self, prompt_samples: List[str]):
        """
        Tests chatting with predefined prompts in raw mode.

        Parameters
        ----------
        prompt_samples : List[str]
            Prompts for a model
        """
        self.chat.process_raw = True

        console_func = "llm_document_analysis.chat.chat.Chat.print_to_console"

        with patch(console_func):
            self.chat.start(self.mock_db, prompt_samples)

        self.validate_calls_raw(prompt_samples)

    def test_process(self):
        """Tests that a prompt was processed."""
        prompt = "Prompt"
        chat = Chat(self.mock_chat_model)
        chat.process(prompt, self.mock_db)
        self.mock_db.query.assert_called_once()
        self.mock_chat_model.generate.assert_called_once()

        calls = self.mock_chat_model.generate.call_args_list
        for call in calls:
            args, kwargs = call
            parameter_name = "prompts"
            assert (
                prompt in args[0]
                or parameter_name in kwargs
                and prompt in kwargs[parameter_name]
            ), "Expected to pass a given prompt to a chat model"

    def test_process_raw(self):
        """Tests that a prompt was processed in a raw format."""
        prompt = "Prompt"
        chat = Chat(self.mock_chat_model)
        chat.process(prompt, self.mock_db, raw=True)
        self.mock_chat_model.generate_raw.assert_called_once()

        calls = self.mock_chat_model.generate_raw.call_args_list
        for call in calls:
            args, kwargs = call
            parameter_name = "prompts"
            assert (
                prompt in args[0]
                or parameter_name in kwargs
                and prompt in kwargs[parameter_name]
            ), "Expected to pass a given prompt to a chat model"
