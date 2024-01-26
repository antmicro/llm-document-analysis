# Copyright (c) 2026 Antmicro <www.antmicro.com>
#
# SPDX-License-Identifier: Apache-2.0


"""Module for testing `openai_chat.py`."""


import pytest
import requests

from llm_document_analysis.chat.history import History, HistoryEntry
from llm_document_analysis.chat.llms.openai import OpenAIChat


@pytest.fixture
def prompt_with_response_history() -> History:
    """Fixture providing history with a prompt and a response."""
    history = History()
    entry = HistoryEntry(
        response="This is a response.", prompt="This is a prompt."
    )
    history.add_entry(entry)
    return history


@pytest.fixture
def single_prompt_history() -> History:
    """Fixture providing history with only a prompt."""
    history = History()
    entry = HistoryEntry(response="", prompt="This is a prompt.")
    history.add_entry(entry)
    return history


@pytest.fixture
def longer_history() -> History:
    """Fixture providing a longer history."""
    history = History()
    for i in range(1, 4):
        entry = HistoryEntry(response=f"{i}. response", prompt=f"{i}. prompt")
        history.add_entry(entry)
    entry = HistoryEntry(response="", prompt="4. prompt")
    history.add_entry(entry)
    return history


@pytest.mark.parametrize(
    "fixture_with_history, openai_history",
    (
        (
            "prompt_with_response_history",
            [
                {"role": "user", "content": "This is a prompt."},
                {"role": "assistant", "content": "This is a response."},
            ],
        ),
        (
            "single_prompt_history",
            [
                {"role": "user", "content": "This is a prompt."},
            ],
        ),
        (
            "longer_history",
            [
                {"role": "user", "content": "1. prompt"},
                {"role": "assistant", "content": "1. response"},
                {"role": "user", "content": "2. prompt"},
                {"role": "assistant", "content": "2. response"},
                {"role": "user", "content": "3. prompt"},
                {"role": "assistant", "content": "3. response"},
                {"role": "user", "content": "4. prompt"},
            ],
        ),
    ),
)
def test_to_openai_history_conversion(
    fixture_with_history, openai_history: list[dict[str, str]], request
):
    """Test a conversion from a History instance to OpenAI history."""
    history = request.getfixturevalue(fixture_with_history)
    assert OpenAIChat._to_openai_history(history) == openai_history


def test_chatting_with_mock_server(monkeypatch):
    """Test chatting with a mock of an OpenAI server."""

    class MockedResponse:
        status_code: int = 200
        text: str = "Successfully sent."

        @staticmethod
        def json() -> dict:
            return {
                "model": "llama3.2:1b",
                "created_at": "2025-04-03T08:39:59.464037539Z",
                "message": {
                    "role": "assistant",
                    "content": "This is a mocked response.",
                },
                "done_reason": "stop",
                "done": True,
                "total_duration": 27023074210,
                "load_duration": 9686718192,
                "prompt_eval_count": 35,
                "prompt_eval_duration": 172347278,
                "eval_count": 376,
                "eval_duration": 17161338615,
            }

    def get_response(*args, **kwargs) -> MockedResponse:
        return MockedResponse()

    monkeypatch.setattr(
        target=requests.Session, name="post", value=get_response
    )
    llm = OpenAIChat(
        model="test",
        server="localhost",
        api_key="test",
        timeout=5,
        port=1234,
    )

    llm.prepare_model()
    response = llm.generate(["A random question."])
    assert response[0][0] == "This is a mocked response."
