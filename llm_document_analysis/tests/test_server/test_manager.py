# Copyright (c) 2026 Antmicro <www.antmicro.com>
#
# SPDX-License-Identifier: Apache-2.0


"""
Module for testing `manager.py`.
"""

from typing import Callable
from unittest.mock import Mock, patch
from uuid import uuid4

import pytest

from llm_document_analysis.config import Config
from llm_document_analysis.server.manager import SessionManager


class TestSessionManager:
    """Class for testing `SessionManager`."""

    MOCK_SESSION_PATH: str = "llm_document_analysis.server.manager.Session"

    def setup_method(self, method: Callable):
        """Initializes `SessionManager`."""
        self.manager = SessionManager()
        self.manager.db = Mock()
        self.manager.chat_model = Mock()
        self.manager.config = Config({})
        self.session_id = str(uuid4())
        self.user_id = str(uuid4())

    def _init(self):
        self.manager.new_session(self.session_id, user_id=self.user_id)
        assert self.manager.exists(
            self.session_id
        ), "Expected id to be in session mapping"  # noqa: E501

    @patch(MOCK_SESSION_PATH, autospec=True)
    def test_new_session(self, mock_session: Mock):
        """Tests that a session was started and stored."""
        self._init()
        mock_session.assert_called_once()

    async def test_invalid_request(self):
        """Tests request raises error without having corresponding session."""
        sample_content = "Sample content"
        chat_id = str(uuid4())
        self._init()

        with pytest.raises(ValueError):
            await self.manager.request(
                self.session_id, chat_id, sample_content
            )

    @patch(MOCK_SESSION_PATH, autospec=True)
    async def test_valid_request(self, mock_session):
        """Tests that the request is processed."""
        chat_id = str(uuid4())
        self._init()
        await self.manager.request(self.session_id, chat_id, "")
        mock_session.return_value.process.assert_called_once()

    def test_exists(self):
        """Tests the existence of the session before and after adding."""
        assert not self.manager.exists(
            self.session_id
        ), "Expected id to not be present in session mapping"

        self._init()

        assert self.manager.exists(
            self.session_id
        ), "Expected id to be present in session mapping"

    def test_invalid_close(self):
        """
        Tests that close method raises error if the session does not exist.
        """
        with pytest.raises(KeyError):
            self.manager.close(self.session_id)

    def test_valid_close(self):
        """Tests closure of the session if the session exists."""
        self._init()

        assert self.manager.exists(
            self.session_id
        ), "Expected id to be present in session mapping"

        self.manager.close(self.session_id)

        assert not self.manager.exists(
            self.session_id
        ), "Expected id to not be present in session mapping"
