# Copyright (c) 2026 Antmicro <www.antmicro.com>
#
# SPDX-License-Identifier: Apache-2.0


"""
Module for testing `history.py`.
"""

from llm_document_analysis.chat.history import (
    History,
    HistoryEntry,
    HistoryIter,
)
from llm_document_analysis.tests.conftest import history_entry_samples


def history_entries_equal(entry1: HistoryEntry, entry2: HistoryEntry):
    """Compare two `HistoryEntry`."""
    return (
        entry1.response == entry2.response
        and entry1.prompt == entry2.prompt
        and entry1.context == entry2.context
    )


class TestHistoryIter:
    """Class for testing `HistoryIter`."""

    def test_valid_next(self):
        """Tests that the iterator contains all the elements."""
        entries = history_entry_samples()
        iterator = HistoryIter(entries)
        assert all(
            map(
                lambda x: history_entries_equal(x[0], x[1]),
                zip(iterator, entries),
            )
        ), "Expected iterator to match list elements, but it doesn't"

    def test_invalid_next(self):
        """Tests that the iterator raises `StopIteration` in the end."""
        iterator = HistoryIter([])
        try:
            next(iterator)
        except StopIteration:
            return
        raise AssertionError("Expected iterator to stop, but it didn't")

    def test_valid_bool(self):
        """Tests the emptiness of the iterator."""
        entries = history_entry_samples()
        iterator = HistoryIter(entries)
        assert iterator, "Expected iterator to not be empty"

        iterator = HistoryIter([])
        assert not iterator, "Expected iterator to be empty"


class TestHistory:
    """Class for testing `History`."""

    def setup_method(self, method):
        """Initialize entries and `History`."""
        self.entries = history_entry_samples()
        self.history = History()
        for entry in self.entries:
            self.history.add_entry(entry)

    def test_add_entry(self):
        """Tests the addition of entries."""
        assert all(
            map(
                lambda x: history_entries_equal(x[0], x[1]),
                zip(self.history, self.entries),
            )
        ), "Expected iterator to match list elements, but it doesn't"

    def test_forget(self):
        """Tests `forget` method of empty and non-empty history."""
        assert len(self.history) != 0, "Expected history to have entries"
        self.history.forget()
        assert len(self.history) == 0, "Expected history to have no entries"
