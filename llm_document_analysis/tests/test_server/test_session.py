# Copyright (c) 2026 Antmicro <www.antmicro.com>
#
# SPDX-License-Identifier: Apache-2.0


"""
Module for testing `session.py`.
"""

from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, create_autospec, patch
from uuid import uuid4

import numpy as np
import pytest

from llm_document_analysis.chat.llms.base import ChatModel
from llm_document_analysis.db import Database
from llm_document_analysis.extract.formats import Document, SourcedParagraph
from llm_document_analysis.retrieval.storage.entry import ChatEntry
from llm_document_analysis.server.session import Session


@pytest.fixture
def ids() -> list[int]:
    """Fixture containing sample document IDs."""
    return list(range(5))


class TestSession:
    """Class for testing `Session`."""

    def setup_method(self, method):
        """Initialize mocks and `Session`."""
        self.mock_db = create_autospec(Database, instance=True)
        self.mock_db.query.return_value = (
            [
                SourcedParagraph(
                    headings=["ParagraphHeading"],
                    sentences=["ParagraphContent"],
                    source="path",
                    filename="name",
                    doc_id=1,
                )
            ],
            np.array([0.8]),
        )
        self.mock_db.retriever = MagicMock()
        self.mock_db.retriever.rank.rank_paragraphs.return_value = np.array(
            [0.8]
        )
        self.patcher = patch("llm_document_analysis.server.session.Chat")
        self.mock_chat = self.patcher.start().return_value
        self.mock_chat.process = AsyncMock()
        self.chat_model = create_autospec(ChatModel, instance=True)
        self.user_id = str(uuid4())
        self.mock_db.get_chat_entry.return_value = ChatEntry(
            uuid=str(uuid4()), creator_id=self.user_id
        )

        self.session = Session(self.mock_db, str(uuid4()), self.user_id)

    def teardown_method(self, method):
        """Finish the patcher."""
        self.patcher.stop()

    def test_remove_chat(self):
        """Tests that a chat can be removed after adding.."""
        chat = self.session.new_chat(self.chat_model)
        self.session.remove_chat(chat.id)

    async def test_process(self):
        """Tests that the processing was delegated to the chat."""
        prompt = "Prompt"
        chat_id = str(uuid4())

        with pytest.raises(ValueError):
            await self.session.process(chat_id, prompt)

        chat = self.session.new_chat(self.chat_model)
        await self.session.process(chat.id, prompt)
        self.mock_chat.process.assert_called_once()

    async def test_process_raw(self):
        """Tests that a direct request was processed."""
        prompt = "Prompt"
        chat_id = str(uuid4())

        with pytest.raises(ValueError):
            await self.session.process(chat_id, prompt)

        chat = self.session.new_chat(self.chat_model)
        await self.session.process(chat.id, prompt, raw=True)
        self.mock_chat.process.assert_called_once()
        assert (
            self.mock_chat.process.call_args.kwargs.get("raw") is True
        ), "Expected session to query the chat with 'raw' flag"

    def test_enable_direct(self):
        """Tests that direct processing was enabled."""
        self.mock_chat.process_raw = False
        chat_id = str(uuid4())

        with pytest.raises(ValueError):
            self.session.toggle_direct(chat_id)

        chat = self.session.new_chat(self.chat_model)
        self.session.toggle_direct(chat.id)
        assert (
            self.mock_chat.process_raw is True
        ), "Expected to change parameter to True"

    def test_disable_direct(self):
        """Tests that direct was disabled."""
        self.mock_chat.process_raw = True
        chat_id = str(uuid4())

        with pytest.raises(ValueError):
            self.session.toggle_direct(chat_id)

        chat = self.session.new_chat(self.chat_model)
        self.session.toggle_direct(chat.id)
        assert (
            self.mock_chat.process_raw is False
        ), "Expected to change parameter to False"

    async def test_add_to_database(self, documents: list[Document]):
        """Tests that a document was added to the database."""
        for doc in documents:
            await self.session.add_to_database(
                doc.path, doc.source_type, Path(doc.path).name, ""
            )
        assert self.mock_db.add_document.call_count == len(
            documents
        ), f"Expected number of calls: {len(documents)}"

    async def test_remove_from_database(self, ids: list[int]):
        """Tests that a document was removed from the database."""
        self.mock_db.get_document_entry.return_value.owner_id = self.user_id
        for id in range(5):
            await self.session.remove_from_database(id)
        assert self.mock_db.remove_document.call_count == len(
            ids
        ), f"Expected number of calls: {len(ids)}"

    def test_add_to_context(self, ids: list[int]):
        """Tests that a document was added to context."""
        self.mock_db.get_chat_entry.return_value.creator_id = self.user_id
        for id in ids:
            self.session.add_to_context("", id)
        assert self.mock_db.add_chat_context_document.call_count == len(
            ids
        ), f"Expected number of calls: {len(ids)}"

    def test_remove_from_context(self, ids: list[int]):
        """Tests that a document was removed from context."""
        self.mock_db.get_chat_entry.return_value.creator_id = self.user_id
        for id in ids:
            self.session.remove_from_context("", id)
        assert self.mock_db.remove_chat_context_document.call_count == len(
            ids
        ), f"Expected number of calls: {len(ids)}"

    async def test_refresh(self, ids):
        """Tests that a document was refreshed."""
        for id in ids:
            await self.session.refresh(id)
        assert self.mock_db.refresh.call_count == len(
            ids
        ), f"Expected number of calls: {len(ids)}"

    def test_clear(self):
        """Tests that clear function of chat is called."""
        chat_id = str(uuid4())

        with pytest.raises(ValueError):
            self.session.clear(chat_id)

        chat = self.session.new_chat(self.chat_model)
        self.session.clear(chat.id)
        self.mock_chat.history.forget.assert_called_once()
