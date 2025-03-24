# Copyright (c) 2026 Antmicro <www.antmicro.com>
#
# SPDX-License-Identifier: Apache-2.0


"""
Module for working with commands in the interactive mode.
"""

import re
import shlex
from argparse import ArgumentError
from typing import TYPE_CHECKING, Callable, Iterable, List, Optional

from llm_document_analysis.chat.commands.parsing import (
    parse_arguments_decorator,
)
from llm_document_analysis.extract.formats import ParserException
from llm_document_analysis.extract.scraping import (
    expand_patterns,
)
from llm_document_analysis.retrieval.storage.entry import (
    ChatDocumentInformation,
    ChatId,
)
from llm_document_analysis.retrieval.storage.exception import (
    DocumentAlreadyExistsError,
    DocumentAlreadyInContextError,
    DocumentAlreadyNotInContextError,
    DocumentNotFoundError,
)
from llm_document_analysis.utils.global_types import SourceTypes
from llm_document_analysis.utils.logger import Logger

if TYPE_CHECKING:
    from llm_document_analysis.chat.chat import Chat
    from llm_document_analysis.server.session import Session


class CommandHandler:
    """
    Class for handling system commands.
    """

    def __init__(
        self,
        session: "Session",
        chat_id: ChatId,
        prefix: str = "!",
        web_ui: bool = True,
    ):
        """
        Creates instance of the CommandHandler.

        Parameters
        ----------
        session : "Session"
            Session instance used for executing commands
        chat_id : ChatId
            ID of the chat where commands are executed
        prefix : str
            Prefix of a prompt to identify whether it is a command
        web_ui : bool
            Whether chat is in web UI or CLI mode
        """
        self.session = session
        self.chat_id = chat_id
        self.prefix = prefix
        self.web_ui = web_ui

        commands = [
            ("help", "Display this message", self.help),
            (
                "document_add",
                "Add documents to the database",
                self.document_add,
            ),
            (
                "document_remove",
                "Remove documents from the context",
                self.document_remove,
            ),
            (
                "ctx_document_add",
                "Add documents to the context",
                self.ctx_document_add,
            ),
            (
                "document_refresh",
                "Refresh selected documents",
                self.document_refresh,
            ),
            ("ctx_clean", "Clean the history", self.ctx_clean),
            (
                "print_paragraph",
                "Print last relevant paragraphs. "
                "All paragraphs are printed by default",
                self.print_paragraph,
            ),
            (
                "list",
                "List documents that are stored in the database/context",
                self.list,
            ),
            (
                "print_last",
                "Print the previous query",
                self.print_last,
            ),
            (
                "direct",
                "Pass the raw input directly to the model",
                self.direct,
            ),
            (
                "get_template",
                "Print the query template of the used model",
                self.get_template,
            ),
            (
                "print_tokenized",
                "Print the tokenized version of a prompt. "
                "If the query is provided, new prompt is used. Otherwise, it "
                "uses the last prompt",
                self.print_tokenized,
            ),
            (
                "stats",
                "Print information about the last query",
                self.stats,
            ),
            (
                "print_full_error",
                "Print the full stack trace of a past exception",
                self.print_full_error,
            ),
        ]

        self.commands = {
            name: {
                "description": description,
                "function": parse_arguments_decorator(
                    f"{self.prefix}{name}", function, description
                ),
            }
            for name, description, function in commands
        }

    def is_system_command(self, prompt: str) -> bool:
        """
        Checks whether a given prompt is a command.

        Parameters
        ----------
        prompt : str
            Prompt for the llm

        Returns
        -------
        bool
            Returns true if the prompt is a command, otherwise - false
        """
        return prompt.strip().startswith(self.prefix)

    def extract_command(self, prompt: str) -> str:
        """
        Strips the whitespaces and the prefix of the prompt. Ensures
        that the command has at least one word.

        Parameters
        ----------
        prompt : str
            Prompt for the llm

        Returns
        -------
        str
            Extracted command

        Raises
        ------
        ValueError
            Raised when the prompt is not a command or
            there is nothing to extract
        """
        prompt = prompt.strip()

        if not prompt or prompt == self.prefix:
            raise ValueError("Wrong input: empty command")

        if not prompt.startswith(self.prefix):
            raise ValueError("Wrong input: not a command")

        return prompt[len(self.prefix) :]

    def handle(self, prompt: str) -> str:
        """
        Provided that the prompt contains a valid command,
        the method identifies the command and passes it to the
        respective method.

        Parameters
        ----------
        prompt : str
            Prompt for the llm

        Returns
        -------
        str
            Response of the command
        """
        try:
            command = self.extract_command(prompt)
        except ValueError as error:
            return str(error)

        response = ""
        try:
            input_list = shlex.split(command)
            command_name = input_list[0]
            args = input_list[1:]

            if command_name in self.commands:
                response = self.commands[command_name]["function"](self, args)
            else:
                return f"There is no such command: {command_name}"
        except ArgumentError as error:
            return f"Parameter error: {error}"
        except ValueError as error:
            return f"Parse error: {error}"

        if response:
            return response
        else:
            return "Done!"

    def process_documents(
        self,
        sources: List[str],
        methods: List[Callable],
        messages: List[str],
    ) -> str:
        """
        Iterates over a list of documents and processes them.

        Parameters
        ----------
        sources : List[str]
            Documents to process
        methods : List[Callable]
            Methods of processing documents
        messages : List[str]
            Messages displayed for processed documents

        Returns
        -------
        str
            Response of the command
        """
        processed = []
        not_processed = []
        not_found = []

        for source, get_entries in self.get_entries_by_sources(sources):
            try:
                doc_info = get_entries()
                assert doc_info.document.id is not None
                for method in methods:
                    method(doc_info.document.id)
                processed.append(doc_info.document.path)
            except DocumentAlreadyInContextError:
                Logger.warning(f"Already in context: {sources}")
                not_processed.append(source)
            except DocumentAlreadyNotInContextError:
                Logger.warning(f"Already not in context: {source}")
                not_processed.append(source)
            except ParserException as ex:
                Logger.warning(ex)
                not_processed.append(source)
            except DocumentNotFoundError:
                Logger.warning(f"No such document: {source}")
                not_found.append(source)
            except ValueError as ex:
                Logger.warning(
                    f"Could not remove document {source} "
                    f"from the database: {ex}"
                )

        return "\n".join(
            filter(
                lambda x: x,
                [
                    f"{messages[0]}: {processed}" if processed else "",
                    f"{messages[1]}: {not_processed}" if not_processed else "",
                    f"Not found: {not_found}" if not_found else "",
                ],
            )
        )

    def ctx_document_add(
        self,
        sources: List[str],
    ) -> str:
        """
        Adds new document to the current analysis.

        Parameters
        ----------
        sources : List[str]
            Documents to add

        Returns
        -------
        str
            Response of the command
        """
        return self.process_documents(
            sources,
            [lambda doc_id: self.session.add_to_context(self.chat.id, doc_id)],
            ["Added to context", "Already in context"],
        )

    def document_remove(
        self,
        sources: List[str],
        purge: bool = False,
    ) -> str:
        """
        Removes the document from the current analysis.

        Parameters
        ----------
        sources : List[str]
            Documents to add
        purge: bool
            Whether to remove the document from the database

        Returns
        -------
        str
            Response of the command
        """
        if purge:
            return self.process_documents(
                sources,
                [
                    lambda doc_id: self.session.remove_from_chat(
                        self.chat.id, doc_id
                    ),
                    self.session.remove_from_database,
                ],
                ["Removed from database", "Already not in context"],
            )
        else:
            return self.process_documents(
                sources,
                [
                    lambda doc_id: self.session.remove_from_context(
                        self.chat.id, doc_id
                    )
                ],
                ["Removed from context", "Already not in context"],
            )

    def document_add(
        self,
        sources: List[str],
        sources_type: Optional[SourceTypes] = SourceTypes.AUTO,
        tag: Optional[str] = "",
        force: bool = False,
        context: bool = True,
    ) -> str:
        """
        Adds new document to the database and context.

        Parameters
        ----------
        sources : List[str]
            Documents to add
        sources_type : Optional[SourceTypes]
            Type of the document
        tag : Optional[str]
            Tag of the document
        force : bool
            Whether to update existing documents
        context : bool
            Whether to add documents to context

        Returns
        -------
        str
            Response of the command
        """
        from tqdm import tqdm

        added = []
        refreshed = []
        existed = []
        failed_to_parse = []
        for source in tqdm(expand_patterns(sources)):
            try:
                try:
                    doc_id = self.session.add_to_database(
                        path=str(source),
                        source_type=sources_type,
                        tag=tag,
                        name=source.name,
                    )
                    self.session.add_to_chat(
                        doc_id=doc_id,
                        chat_id=self.chat.id,
                        context=context,
                    )
                    added.append(source)
                except DocumentAlreadyExistsError as ex:
                    if force:
                        assert ex.id is not None
                        self.session.refresh(ex.id)
                        refreshed.append(source)
                    else:
                        Logger.warning(
                            "Document already exists in the database:", source
                        )
                        existed.append(source)
            except ParserException as ex:
                Logger.warning(ex)
                failed_to_parse.append(source)
            except ValueError as ex:
                Logger.warning(
                    "Could not add the document to the database "
                    f"{source}: {ex}"
                )
        return "\n".join(
            filter(
                lambda x: x,
                [
                    f"Added: {added}" if added else "",
                    f"Refreshed: {refreshed}" if refreshed else "",
                    f"Existed before: {existed}" if existed else "",
                    f"Failed to parse: {failed_to_parse}"
                    if failed_to_parse
                    else "",  # noqa: E501
                ],
            )
        )

    def document_refresh(
        self,
        sources: List[str],
        force: bool = False,
    ) -> str:
        """
        Refreshes a document.

        Parameters
        ----------
        sources : List[str]
            Documents to add
        force: bool
            Whether to update existing documents

        Returns
        -------
        str
            Response of the command
        """
        if force:
            print("Refreshing all documents...")
        else:
            print(
                "Skipping unchanged documents. Use flag --force if you wish to update all documents."  # noqa: E501
            )

        return self.process_documents(
            sources,
            [lambda doc_id: self.session.refresh(doc_id, force)],
            ["Refreshed", "Failed to parse"],
        )

    def ctx_clean(self) -> str:
        """
        Cleans up the history.

        Returns
        -------
        str
            Response of the command
        """
        self.session.clear(self.chat_id)

        return "**Cleaned the context successfully.**"

    def help(self) -> str:
        """
        Help function for commands.

        Returns
        -------
        str
            Help text
        """
        help_text = "# Commands\n"
        help_text += "\n".join(
            [
                "  `" + name + "` - " + entry["description"] + "\n"
                for name, entry in self.commands.items()
            ]
        )
        help_text += (
            "\n\nFor a specific command help, "
            "type: `<command> -h` or `<command> --help`"
        )
        return help_text

    def remove_myst_directives(self, sentences: str) -> str:
        """
        Remove unsupported MyST directives and quirks.

        MyST and Markdown parsers are not compatible. For example MyST code:
        ```bash do-sth  is not parsable by Markdown parser. This function
        converts such a construct to Markdown by removing MyST directives
        in code snippets. Also, removes indentation with more than 4 spaces,
        paragraph marks, and so on.

        Parameters
        ----------
        sentences : str
            Sentences to sanitize.

        Returns
        -------
        str
            Sanitized sentences.
        """
        # Remove MyST directives.
        pattern = r"```[a-zA-Z0-9]+\ [a-zA-Z0-9\-=]+"
        matches = re.findall(pattern, sentences, re.MULTILINE)

        for match in matches:
            replaced = match
            replacement = replaced.split(" ")[0]
            sentences = sentences.replace(replaced, replacement, 1)

        # Remove more than 4 spaces. Misread by showdownjs as code snippet.
        pattern = r"^ {5,}"
        matches = re.findall(pattern, sentences, re.MULTILINE)

        replacement = " " * 4
        for match in matches:
            replaced = match
            sentences = sentences.replace(replaced, replacement, 1)

        # Remove paragraph marks.
        sentences = sentences.replace("¶", "")

        return sentences

    def print_paragraph(self, indices: Optional[List[int]] = None) -> str:
        """
        Prints paragraphs that were looked up by the model relevant to
        the last prompt. All paragraphs are printed by default.

        Parameters
        ----------
        indices : Optional[List[int]]
            Optional indices of paragraphs if only specific paragraphs
            are needed

        Returns
        -------
        str
            Formatted list of paragraphs with content
        """
        history_entry = self.session.get_history(self.chat_id).last()
        paragraphs = []

        if history_entry:
            paragraphs = history_entry.paragraphs
        if not paragraphs:
            return "**No recent paragraphs.**"

        if not indices:
            indices = [i + 1 for i in range(len(paragraphs))]
        else:
            indices = list(set(indices))
            for doc_id in indices:
                if doc_id < 1 or doc_id > len(paragraphs):
                    return f"**Wrong document index: {doc_id}**"

        paragraphs = [paragraphs[i - 1] for i in indices]

        formatted_paragraphs = []
        for p in paragraphs:
            sentences = "\n".join(p.sentences)
            sentences = self.remove_myst_directives(sentences)
            q_score = round(p.query_score * 100, 2)
            r_score = round(p.response_score * 100, 2)

            if self.web_ui:
                title = (
                    f"---\n### <a onclick=\"requestFile('{p.source}');\">"
                    + f"{p.filename}</a> "
                )
            else:
                title = f"---\n### {p.filename} > "

            formatted = (
                " > ".join(p.headings)
                + f" (query relation: {q_score}%) "
                + f" (response relation: {r_score}%) "
                + f"\n\n{sentences}"
            )
            formatted_paragraphs.append(title + formatted)

        return "\n\n".join(formatted_paragraphs)

    def list(
        self,
        context_only: Optional[bool] = False,
        sort: Optional[bool] = True,
        reverse: Optional[bool] = False,
    ) -> str:
        """
        List documents that are stored in the database/context.

        Parameters
        ----------
        context_only : Optional[bool]
            Prints only documents in context if true
        sort : Optional[bool]
            Sorts documents by path
        reverse : Optional[bool]
            Reverses the order

        Returns
        -------
        str
            Formatted list of documents
        """
        from rich.text import Text

        documents = list(self.get_entries())

        if sort:
            documents = sorted(documents, key=lambda x: x.document.path)
        if reverse:
            documents = reversed(documents)
        in_context = [
            document_information.document
            for document_information in documents
            if document_information.chat.context
        ]
        if context_only:
            if not in_context:
                return "**Context is empty.**\n"

            return "\n".join(map(lambda x: x.path, in_context))
        else:
            if not documents:
                return "**No documents loaded.**\n"

            response = Text()
            not_in_context = [
                document_information.document
                for document_information in documents
                if not document_information.chat.context
            ]

            def render_list(docs, label, style):
                response.append(f"{label}:\n")
                response.append(
                    Text("\n").join(
                        [
                            Text(f"  {document.path}", style=style)
                            for document in docs
                        ]
                    )
                )
                response.append("\n")

            if in_context:
                render_list(in_context, "In context", "green")
            if not_in_context:
                render_list(not_in_context, "Not in context", "red")
            return response

    def print_last(
        self,
        brief: Optional[bool] = False,
    ) -> str:
        """
        Prints the previous query.

        Parameters
        ----------
        brief: Optional[bool]
            Print the prompt without additional data.

        Returns
        -------
        str
            Previous query to the model
        """
        history_entry = self.session.get_history(self.chat_id).last()

        if not history_entry:
            return "**Chat history is empty.**"

        if brief:
            result = f"## Prompt\n```{history_entry.prompt}```\n"
        else:
            result = f"## Full prompt\n```{history_entry.full_prompt}```\n"
        result += f"\n## Response\n{history_entry.response}"

        return result

    def print_tokenized(
        self, query: Optional[str] = None, as_text: Optional[bool] = True
    ) -> str:
        """
        Prints the tokenized version of a prompt.

        If the query is provided, new prompt is used. Otherwise, it
        uses the last prompt.

        Parameters
        ----------
        query : Optional[str]
            User request
        as_text : Optional[bool]
            Whether the output of the command should be in textual format

        Returns
        -------
        str
            Input tokens
        """
        tokenizer = self.chat.chat_model.tokenizer

        if query is None:
            history_entry = self.session.get_history(self.chat_id).last()

            if not history_entry:
                return "**Chat history is empty.**"

            if not history_entry.full_prompt:
                return (
                    f"`{self.prefix}print_tokenized` have not received any"
                    " prompt. So, an attempt was made to use the last prompt."
                    " However, the last prompt is empty."
                    "Please, provide any prompt to use this command."
                )

            tokens = tokenizer.encode(history_entry.full_prompt)
        else:
            tokens, _ = self.session.create_request(query, return_tokens=True)

        if as_text:
            tokens = tokenizer.decode(tokens, merge=False)
        return str(tokens)

    def direct(
        self,
        query: Optional[str] = None,
        hold: Optional[bool] = False,
    ) -> str:
        """
        Pass the raw input directly to the model.

        Parameters
        ----------
        query: Optional[str]
            Raw input passed to the model
        hold: Optional[bool]
            Toggle processing raw input for future queries

        Returns
        -------
        str
            Response of the command
        """
        if hold:
            print(self.session.toggle_direct(self.chat_id))

        if query:
            history_entry = self.session.process(
                chat_id=self.chat_id, prompt=query, raw=True
            )
            return history_entry.response
        else:
            return (
                "If you would like to ask a question, provide it with --query"
            )

    def get_template(self) -> str:
        """
        Prints the query template of the used model.
        """
        return self.chat.chat_model.get_template()

    def stats(self) -> str:
        """
        Prints information about the processing time of the last query.
        """
        history_entry = self.session.get_history(self.chat_id).last()

        if not history_entry:
            return "**No stats have been collected yet. Please ask a question first.**"  # noqa

        result = "## Stats\n"
        if history_entry.retrieval_time:
            result += "Retrieval time: "
            result += f"{round(history_entry.retrieval_time, 3)} s\n"
        if history_entry.llm_processing_time:
            result += "LLM processing time: "
            result += f"{round(history_entry.llm_processing_time, 3)} s\n"
        if history_entry.total_time:
            result += "Overall time: "
            result += f"{round(history_entry.total_time, 3)} s\n"
        return result

    def print_full_error(self) -> str:
        """
        Print the full stack trace of a past exception.
        """
        if not self.session.exception and not self.session.trace:
            return "**There are no errors to display.**"
        else:
            return f"Exception: {self.session.exception}\nStack trace:\n{self.session.trace}"  # noqa

    def get_entries(self) -> Iterable[ChatDocumentInformation]:
        """
        Returns all entries for a current user.

        Returns
        -------
        Iterable[ChatDocumentInformation]
            Retrieved chat document entries
        """
        return self.session.get_chat_document_entries(self.chat.id)

    def get_entries_by_sources(
        self, sources: List[str]
    ) -> Iterable[tuple[str, Callable[[], ChatDocumentInformation]]]:
        """
        Wrapper for `Database.get_chat_document_entries`.

        It creates callable that throws an exception in case a given source
        does not exist.

        Parameters
        ----------
        sources : List[str]
            Sources of documents to retrieve

        Returns
        -------
        Iterable[tuple[str, Callable[[], ChatDocumentInformation]]]
            For each document: path and a function that returns entries
            (document in the database) or raises exception
            (no such document in the database)
        """  # noqa: E501
        entries = self.get_entries()

        if not sources:
            return map(lambda x: (x.document.path, lambda: x), entries)

        mapped_entries = {
            entry.document.path: entry for entry in self.get_entries()
        }

        def ensure(path: str):
            def _ensure():
                if entry := mapped_entries.get(path):
                    return entry
                raise DocumentNotFoundError(path=path)

            return path, _ensure

        return map(ensure, map(str, expand_patterns(sources)))

    @property
    def chat(self) -> "Chat":
        return self.session._ensure_chat(self.chat_id, "CommandHandler.chat")
