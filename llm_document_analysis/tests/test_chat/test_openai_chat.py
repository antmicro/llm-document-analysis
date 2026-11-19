# Copyright (c) 2026 Antmicro <www.antmicro.com>
#
# SPDX-License-Identifier: Apache-2.0


"""Module for testing `openai_chat.py`."""


from unittest.mock import AsyncMock, patch

import httpx
from openai import APIConnectionError
from openai.types.chat import (
    ChatCompletion,
    ChatCompletionChunk,
    ChatCompletionMessage,
)
from openai.types.chat.chat_completion import Choice, CompletionUsage
from openai.types.chat.chat_completion_chunk import (
    Choice as ChunkChoice,
)
from openai.types.chat.chat_completion_chunk import (
    ChoiceDelta,
)

from llm_document_analysis.chat.llms.openai import (
    CONNECTION_ERROR,
    OpenAIChat,
)


def _llm() -> OpenAIChat:
    """Creates a prepared OpenAIChat instance."""
    llm = OpenAIChat(
        model="test",
        server="localhost",
        api_key="test",
        port=1234,
    )
    llm.prepare_model()

    return llm


def _connection_error() -> APIConnectionError:
    """Creates an APIConnectionError with a mock request attached."""
    return APIConnectionError(
        request=httpx.Request(
            "POST", "http://localhost:1234/v1/chat/completions"
        )
    )


def _chunk(content: str) -> ChatCompletionChunk:
    """Creates a mocked streaming chunk."""
    return ChatCompletionChunk(
        id="mock",
        choices=[
            ChunkChoice(
                delta=ChoiceDelta(content=content),
                finish_reason="stop",
                index=0,
            )
        ],
        created=1786469655,
        model="llama3.2:1b",
        object="chat.completion.chunk",
    )


async def test_chatting_with_mock_server():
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
        "openai.resources.chat.completions.AsyncCompletions.create",
        new_callable=AsyncMock,
        return_value=mock_response,
    ):
        llm = OpenAIChat(
            model="test",
            server="localhost",
            api_key="test",
            port=1234,
        )
        llm.prepare_model()

        response, _, _ = await llm.generate("A random question.")

        assert response == "This is a mocked response."


async def test_connection_error_returns_error_message():
    """Test that a connection error returns an error message."""
    with patch(
        "openai.resources.chat.completions.AsyncCompletions.create",
        new_callable=AsyncMock,
        side_effect=APIConnectionError(request=None),
    ):
        llm = _llm()
        response, _, _ = await llm.generate("A random question.")

        assert response == CONNECTION_ERROR


async def test_streaming_connection_error_returns_error_message():
    """Test that a connection error in a streaming request returns an error message."""  # noqa: E501
    with patch(
        "openai.resources.chat.completions.AsyncCompletions.create",
        new_callable=AsyncMock,
        side_effect=APIConnectionError(request=None),
    ):
        llm = _llm()
        response, _, _ = await llm.generate("A random question.", stream=True)

        assert response == CONNECTION_ERROR


async def test_streaming_survives_mid_stream_connection_error():
    """Test that a connection error during streaming yields an error chunk."""  # noqa: E501

    async def failing_stream():
        yield _chunk("partial ")
        raise _connection_error()

    with patch(
        "openai.resources.chat.completions.AsyncCompletions.create",
        new_callable=AsyncMock,
        return_value=failing_stream(),
    ):
        llm = _llm()
        response, _, _ = await llm.generate("A random question.", stream=True)
        print(repr(response))
        chunks = [chunk.choices[0].delta.content async for chunk in response]

    assert chunks == ["partial ", CONNECTION_ERROR]


async def test_get_models_with_unreachable_server():
    """Test that get_models returns an empty list on connection error."""
    with patch("openai.resources.models.AsyncModels.list") as mock_list:
        mock_list.side_effect = APIConnectionError(request=None)

        llm = _llm()
        assert await llm.get_models() == []
