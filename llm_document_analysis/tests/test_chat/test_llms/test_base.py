# Copyright (c) 2026 Antmicro <www.antmicro.com>
#
# SPDX-License-Identifier: Apache-2.0


"""
Module for testing the base `ChatModel` class.
"""

from llm_document_analysis.chat.llms.vllm.base import VLLMModel


class TestChatModel:
    """
    Class for testing `ChatModel`.
    """

    def setup_method(self, method):
        """Initialize `VLLMModel` - implementation of `ChatModel."""
        self.chat_model = VLLMModel(
            model_path="mock_path",
            chat_template="",
            tokens={},
            max_len=2048,
            max_response_len=1024,
        )

    def test_get_template_no_tokens(self):
        """Tests printing the chat template."""
        self.chat_model.chat_template = "chat template"

        result = self.chat_model.get_template()

        assert (
            result == self.chat_model.chat_template
        ), "Expected the result to match the template"

    def test_get_template_with_tokens(self):
        """Tests printing the chat template with substituted tokens."""
        self.chat_model.chat_template = "<eos_token> template <bos_token>"
        self.chat_model.tokens = {
            "eos_token": "start test",
            "bos_token": "end test",
            "suffix": "not a token",
        }
        result = self.chat_model.get_template()
        expected = "<start test> template <end test>\n suffix: \n not a token"

        assert result == expected, "Expected the result to match the template"
