# Copyright (c) 2026 Antmicro <www.antmicro.com>
#
# SPDX-License-Identifier: Apache-2.0


"""Module for testing `openai_chat.py`."""


from unittest.mock import patch

from openai.types.chat import ChatCompletion, ChatCompletionMessage
from openai.types.chat.chat_completion import Choice, CompletionUsage

from llm_document_analysis.chat.llms.openai import OpenAIChat


def test_chatting_with_mock_server():
    """Test chatting with a mock of an OpenAI server."""
    mock_response = ChatCompletion(
        id="mock",
        object="chat.completion",
        created=1786469655,
        model="llama3.2:1b",
        choices=[
            Choice(
                index=0,
                message=ChatCompletionMessage(
                    role="assistant", content="This is a mocked response."
                ),
                finish_reason="stop",
            )
        ],
        usage=CompletionUsage(
            prompt_tokens=3, completion_tokens=5, total_tokens=8
        ),
    )

    with patch(
        "openai.resources.chat.completions.Completions.create"
    ) as mock_create:
        mock_create.return_value = mock_response

        llm = OpenAIChat(
            model="test",
            server="localhost",
            api_key="test",
            port=1234,
        )

        llm.prepare_model()
        response, _, _ = llm.generate("A random question.")
        assert response == "This is a mocked response."
