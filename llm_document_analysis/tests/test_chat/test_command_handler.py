# Copyright (c) 2026 Antmicro <www.antmicro.com>
#
# SPDX-License-Identifier: Apache-2.0


"""
Module for testing `command_handler.py`.
"""

from pathlib import Path
from unittest.mock import Mock, patch
from uuid import uuid4

import pytest

from llm_document_analysis.chat.commands.command_handler import CommandHandler
from llm_document_analysis.extract.formats import StoredDocument
from llm_document_analysis.retrieval.storage.entry import (
    ChatDocumentEntry,
    ChatDocumentInformation,
    DocumentEntry,
)
from llm_document_analysis.retrieval.storage.exception import (
    DocumentAlreadyExistsError,
)
from llm_document_analysis.tests.conftest import (
    document_samples,
    history_entry_samples,
)


class TestCommandHandler:
    """Class for testing `CommandHandler`."""

    def setup_method(self, method):
        """Initialize `CommandHandler`."""
        self.chat_id = str(uuid4())
        self.document_samples = document_samples()
        self.patcher = patch(
            "llm_document_analysis.chat.commands.command_handler.expand_patterns",  # noqa: E501
            return_value=[Path(source) for source in self.sources],
        )
        self.patcher.start()
        self.mock_session = Mock()
        self.mock_history = Mock()
        self.mock_session.get_history.return_value = self.mock_history
        self.mock_session.get_chat_document_entries.return_value = []
        self.commandHandler = CommandHandler(self.mock_session, self.chat_id)

    @property
    def sources(self) -> list[str]:
        return [str(doc.path) for doc in document_samples()]

    def teardown_method(self, method):
        self.patcher.stop()

    def assert_calls(self, attr: str, n: int | None = None):
        n = n if n is not None else len(self.sources)
        assert (
            getattr(self.mock_session, attr).call_count == n
        ), f"Expected number of {attr} calls: {n}"

    def add_documents(self, context: bool = False):
        entries = [
            ChatDocumentInformation(
                document=DocumentEntry(
                    path=doc.path,
                    owner_id="",
                    source_type="",
                    tag="",
                    name="",
                    hash="",
                    id=i,
                ),
                chat=ChatDocumentEntry(
                    doc_id=i,
                    chat_id="",
                    added_by="",
                    context=context,
                    id=i,
                ),
            )
            for i, doc in enumerate(self.document_samples)
        ]
        self.mock_session.get_chat_document_entries.return_value = entries
        return entries

    def test_extract_command(self):
        """Test for utility method `extract_command`."""
        prompt = "  !command   "

        result = self.commandHandler.extract_command(prompt)

        assert result == "command", "Expected the result to match the sample"

    def test_extract_empty_command(self):
        """
        Test for utility method `extract_command`
        when the command is empty.
        """
        prompt = ""

        with pytest.raises(ValueError) as error:
            self.commandHandler.extract_command(prompt)

        assert (
            str(error.value) == "Wrong input: empty command"
        ), "Expected ValueError to be raised"

    def test_extract_command_no_prefix(self):
        """
        Test for utility method `extract_command`
        when the command doesn't start with the prefix.
        """
        prompt = "  command   "

        with pytest.raises(ValueError) as error:
            self.commandHandler.extract_command(prompt)

        assert (
            str(error.value) == "Wrong input: not a command"
        ), "Expected ValueError to be raised"

    def test_handle(self):
        """Test for the utility method `handle`."""
        self.commandHandler.commands = {
            "test_command": {
                "description": "This is a test command",
                "function": lambda self, args: " ".join(args),
            },
        }
        prompt = "!test_command first_arg second_arg"

        result = self.commandHandler.handle(prompt)

        assert (
            result == "first_arg second_arg"
        ), "Expected the result to match the sample"

    def test_handle_no_value(self):
        """
        Test for the utility method `handle`
        when the function doesn't return a value.
        """
        self.commandHandler.commands = {
            "test_command_no_value": {
                "description": "This is a test command",
                "function": lambda self, args: None,
            },
        }
        prompt = "!test_command_no_value first_arg second_arg"

        result = self.commandHandler.handle(prompt)

        assert result == "Done!", "Expected the result to match the sample"

    def test_handle_no_command(self):
        """
        Test for the utility method `handle`
        when there is no such command.
        """
        prompt = "!command"

        result = self.commandHandler.handle(prompt)

        assert (
            result == "There is no such command: command"
        ), "Expected the result to match the sample"

    def test_handle_value_error(self):
        """
        Test for the utility method `handle`
        when `extract_command` raises ValueError.
        """
        prompt = "command"

        result = self.commandHandler.handle(prompt)

        assert (
            result == "Wrong input: not a command"
        ), "Expected the result to match the sample"

    def test_ctx_document_add_empty_database(self):
        """
        Test for command `!ctx_document_add`
        when the documents are not in the database.
        """
        self.commandHandler.ctx_document_add(self.sources)
        self.assert_calls("add_to_context", 0)

    def test_ctx_document_add_already_added(self):
        """
        Test for command `!ctx_document_add`
        when the documents are already in the context.
        """
        self.commandHandler.ctx_document_add(self.sources)
        self.assert_calls("add_to_context", 0)

    def test_document_remove(self):
        """
        Test for command `!document_remove`.
        """
        self.add_documents(context=True)
        self.commandHandler.document_remove(self.sources)
        self.assert_calls("remove_from_context")

    def test_document_remove_empty_context(self):
        """
        Test for command `!document_remove`
        when the documents are not in the context.
        """
        self.add_documents(context=False)
        self.commandHandler.document_remove(self.sources)
        self.assert_calls("remove_from_context")
        self.assert_calls("remove_from_chat", 0)
        self.assert_calls("remove_from_database", 0)

    def test_document_remove_purge(self):
        """
        Test for command `!document_remove --purge`.
        """
        self.add_documents()
        self.commandHandler.document_remove(self.sources, purge=True)
        self.assert_calls("remove_from_chat")
        self.assert_calls("remove_from_database")

    def test_document_remove_purge_empty_database(self):
        """
        Test for command `!document_remove --purge`.
        when the documents are not in the database.
        """
        self.commandHandler.document_remove(self.sources, purge=True)
        self.assert_calls("remove_from_chat", 0)
        self.assert_calls("remove_from_database", 0)

    def test_document_add(self):
        """Test for command `!document_add`."""
        self.commandHandler.document_add(self.sources)
        self.assert_calls("add_to_database")
        self.assert_calls("add_to_chat")

    def test_document_add_already_added(self):
        """Test for command `!document_add`
        when the documents are already in the database and context.
        """
        entries = self.add_documents()
        path_to_id = {
            doc_info.document.path: doc_info.document.id
            for doc_info in entries
        }

        def side_effect(path, *args, **kwargs):
            raise DocumentAlreadyExistsError(path=path, id=path_to_id[path])

        self.mock_session.add_to_database.side_effect = side_effect

        self.commandHandler.document_add(self.sources)
        self.assert_calls("add_to_database")
        self.assert_calls("add_to_chat", 0)

    def test_document_force(self):
        """
        Test for command `!document_add --force`.
        """
        entries = self.add_documents()
        path_to_id = {
            doc_info.document.path: doc_info.document.id
            for doc_info in entries
        }

        def side_effect(path, *args, **kwargs):
            raise DocumentAlreadyExistsError(path=path, id=path_to_id[path])

        self.mock_session.add_to_database.side_effect = side_effect
        self.commandHandler.document_add(self.sources, force=True)
        self.assert_calls("refresh")

    def test_document_refresh(self):
        """Test for command `!document_refresh`."""
        self.add_documents()
        self.commandHandler.document_refresh(self.sources)
        self.assert_calls("refresh")

    def test_ctx_clean(self):
        """Test for command `!ctx_clean`."""
        self.commandHandler.ctx_clean()
        self.mock_session.clear.assert_called_once()

    def test_help(self):
        """Test for command `!help`."""
        commands = self.commandHandler.commands.items()
        expected_result = "# Commands\n"
        expected_result += "\n\n".join(
            [
                "  `" + name + "` - " + entry["description"]
                for name, entry in commands
            ]
        )
        expected_result += (
            "\n\n\nFor a specific command help,"
            " type: `<command> -h` or `<command> --help`"
        )

        result = self.commandHandler.help()

        assert (
            result == expected_result
        ), "Expected the result to match the sample"

    def test_print_paragraph(self):
        """Test for command `!print_paragraph`."""
        samples = history_entry_samples()
        self.mock_history.last.return_value = samples[0]
        paragraphs = samples[0].paragraphs
        sentences = "\n".join(paragraphs[0].sentences)
        q_score = round(paragraphs[0].query_score * 100, 2)
        r_score = round(paragraphs[0].response_score * 100, 2)

        expected_result = (
            f"---\n### <a onclick=\"requestFile('{paragraphs[0].source}');\">"
            + f"{paragraphs[0].filename}</a> "
            + " > ".join(paragraphs[0].headings)
            + f" (query relation: {q_score}%) "
            + f" (response relation: {r_score}%) "
            + f"\n\n{sentences}"
        )

        result = self.commandHandler.print_paragraph()

        assert (
            result == expected_result
        ), "Expected the result to match the sample"

    def test_print_paragraph_wrong_index(self):
        """Test for command `!print_paragraph --indices."""
        self.mock_history.last.return_value = history_entry_samples()[0]

        result = self.commandHandler.print_paragraph(indices=[2])

        assert (
            result == "**Wrong document index: 2**"
        ), "Expected the result to match the sample"

    def test_print_paragraph_empty_history(self):
        """
        Test for command `!print_paragraph`
        when the chat history is empty.
        """
        self.mock_history.last.return_value = None

        result = self.commandHandler.print_paragraph()

        assert (
            result == "**No recent paragraphs.**"
        ), "Expected the result to match the sample"

    def test_list(self, stored_documents: list[StoredDocument]):
        """Test for command `!list`."""
        lines = [
            line
            for line in self.commandHandler.list().split("\n")
            if all(
                map(lambda i: i not in line, ["In context", "Not in context"])
            )
        ]
        assert len(lines) == len(
            stored_documents
        ), f"Expected number of documents: {len(stored_documents)}"

    def test_list_context_only(self):
        """Test for command `!list --context_only`."""
        entries = self.add_documents(context=True)
        entries[0].chat.context = False  # noqa: E501
        n_context = len(list(filter(lambda x: x.chat.context, entries)))
        lines = self.commandHandler.list(context_only=True).split("\n")
        assert (
            len(lines) == n_context
        ), f"Expected number of documents in context: {n_context}"

    def test_print_last(self):
        """Test for command `!print_last`."""
        self.mock_history.last.return_value = history_entry_samples()[0]
        samples = history_entry_samples()
        expected_result = (
            f"## Full prompt\n```None```\n\n## Response\n{samples[0].response}"
        )

        result = self.commandHandler.print_last()

        assert (
            result == expected_result
        ), "Expected the result to match the history sample"

    def test_print_last_brief(self):
        """Test for command `!print_last --brief`."""
        self.mock_history.last.return_value = history_entry_samples()[0]
        samples = history_entry_samples()
        expected_result = (
            f"## Prompt\n```{samples[0].prompt}```\n\n## "
            f"Response\n{samples[0].response}"
        )

        result = self.commandHandler.print_last(brief=True)

        assert (
            result == expected_result
        ), "Expected the result to match the history sample"

    def test_print_last_empty_history(self):
        """
        Test for command `!print_last`
        when the chat history is empty.
        """
        self.mock_history.last.return_value = None

        result = self.commandHandler.print_last()

        assert (
            result == "**Chat history is empty.**"
        ), "Expected the result to match the sample"

    def test_direct_query(self):
        """Test for command `!direct --query`."""
        sample_entry = history_entry_samples()[1]
        self.mock_session.process.return_value = sample_entry

        result = self.commandHandler.direct(query=sample_entry.prompt)

        assert (
            result == sample_entry.response
        ), "Expected the result to match the sample"

    def test_direct_hold(self):
        """Test for command `!direct --hold`."""
        self.mock_session.toggle_direct = Mock()

        result = self.commandHandler.direct(hold=True)

        self.mock_session.toggle_direct.assert_called_once()

        assert (
            result
            == "If you would like to ask a question, provide it with --query"
        ), "Expected the result to match the sample"

    def test_get_template(self):
        """Test for command `!get_template`."""
        self.commandHandler.get_template()
        self.mock_session._ensure_chat.assert_called_once()

    def test_stats(self):
        """Test for command `!stats`."""
        self.mock_history.last.return_value = history_entry_samples()[0]
        samples = history_entry_samples()
        expected_result = (
            f"## Stats\n"
            f"Retrieval time: {samples[0].retrieval_time} s\n"
            f"LLM processing time: {samples[0].llm_processing_time} s\n"
            f"Overall time: {samples[0].total_time} s\n"
        )

        result = self.commandHandler.stats()

        assert (
            result == expected_result
        ), "Expected the result to match the history sample"

    def test_stats_empty_history(self):
        """
        Test for command `!stats`
        when the chat history is empty.
        """
        self.mock_history.last.return_value = None

        result = self.commandHandler.stats()

        assert result == (
            "**No stats have been collected yet. "
            "Please ask a question first.**"
        ), "Expected the result to match the sample"

    def test_print_full_error(self):
        """Test for command `!print_full_error`."""
        self.mock_session.exception = "Test exception"
        self.mock_session.trace = "Test stack trace"

        result = self.commandHandler.print_full_error()
        expected_result = (
            "Exception: Test exception\nStack trace:\nTest stack trace"
        )

        assert (
            result == expected_result
        ), "Expected the result to match the history sample"

    def test_print_full_error_no_error(self):
        """
        Test for command `!print_full_error`
        when no errors have occurred.
        """
        self.mock_session.exception = None
        self.mock_session.trace = None

        result = self.commandHandler.print_full_error()
        expected_result = "**There are no errors to display.**"

        assert (
            result == expected_result
        ), "Expected the result to match the history sample"
