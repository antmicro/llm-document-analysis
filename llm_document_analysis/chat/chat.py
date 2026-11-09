# Copyright (c) 2026 Antmicro <www.antmicro.com>
#
# SPDX-License-Identifier: Apache-2.0


"""
Module containing chatting mechanism.
"""

import re
import readline  # noqa
import time
from typing import Iterator, List, Optional, Tuple, Union
from uuid import uuid4

from llama_cpp.llama_types import CreateCompletionStreamResponse
from openai import Stream
from rich.text import Text

from llm_document_analysis.chat.commands.command_handler import CommandHandler
from llm_document_analysis.chat.history import (
    History,
    HistoryEntry,
    RankedParagraph,
)
from llm_document_analysis.chat.llms.base import ChatModel
from llm_document_analysis.cli import LOCAL_ID
from llm_document_analysis.db import Database
from llm_document_analysis.extract.scraping import ensure_nltk_corpus
from llm_document_analysis.retrieval.storage.entry import UserId
from llm_document_analysis.utils.logger import Logger


class Chat:
    """
    Class containing chat specific mechanisms.
    """

    def __init__(
        self,
        chat_model: ChatModel,
        id: str | None = None,
        max_context_entries: int = 5,
        without_history: bool = True,
        prompt_prefix: str = ">>>",
        process_raw: bool = False,
        streaming: bool = False,
    ):
        """
        Creates chat instance.

        Parameters
        ----------
        chat_model : ChatModel
            Instance of the LLM model,
            which will generate responses to questions
        id: str | None
            ID of the chat to override automatic ID generation
        max_context_entries : int
            Maximum number of context entries included in the request
        without_history : bool
            Whether history should be included in request's context
        prompt_prefix : str
            Prefix printed before prompt
        process_raw : bool
            Whether raw input should be passed directly to the model
        streaming : bool
            Whether the response should be printed iteratively in chunks
        """
        from rich.console import Console

        self.id = id or str(uuid4())
        self.chat_model = chat_model

        self.max_context_entries = max_context_entries

        self.console = Console()
        self.history = History()
        self.without_history = without_history

        self.prompt_prefix = prompt_prefix
        self.process_raw = process_raw
        self.streaming = streaming
        self.command_handler = None

    def set_command_handler(self, command_handler: CommandHandler):
        """
        Enables interactive commands according to the command handler.

        Parameters
        ----------
        command_handler : CommandHandler
            Command handler to set
        """
        self.command_handler = command_handler

    def set_chat_history(self, db: Database):
        """
        Adds history entries from the database to chat history.
        Used when restoring an existing chat.
        """
        entries = db.get_chat_history_entries(chat_id=self.id)
        self.history = History(list(entries))

    def start(
        self,
        db: Database,
        prepared_questions: Optional[List[str]] = None,
    ):
        """
        Initializes chat.

        Prepares environment and model and manages exceptions.

        Parameters
        ----------
        db : Database
            Database used for obtaining context
        prepared_questions : Optional[List[str]]
            List of questions to answer and exit.
            If None, user will have to provide them.
        """
        with self.console.status("Preparing environment\n"):
            self.history.forget()
            ensure_nltk_corpus()
            self.chat_model.prepare_model()
        try:
            self._chat(db, prepared_questions)
        except KeyboardInterrupt:
            Logger.info("Chat interrupted with Keyboard exception")

    def _chat(
        self,
        db: Database,
        prepared_questions: Optional[List[str]] = None,
    ):
        """
        The main chat mechanism.

        Retrieves prompts, queries the database, updates history,
        and presents the results.

        Parameters
        ----------
        db : Database
            Database used for obtaining context
        prepared_questions : Optional[List[str]]
            List of questions to answer and exit.
            If None, user will have to provide them.
        """
        questions = self.iter_question(prepared_questions)
        while True:
            # Get next prompt
            try:
                try:
                    prompt = next(questions)
                except StopIteration:
                    break
                if prompt is None or len(prompt.strip()) == 0:
                    # Continue when prompt is empty
                    continue
                entry = self.process(
                    prompt, db, stream=self.streaming, raw=self.process_raw
                )
                if (
                    not self.streaming
                    or self.command_handler.is_system_command(prompt)
                ):
                    self.print_to_console(entry.format_console())

            except EOFError:
                print("Exiting...")
                exit()

    def process(
        self,
        prompt: str,
        db: Database,
        use_console_status: bool = True,
        stream: bool = False,
        raw: bool = False,
        user_id: UserId = LOCAL_ID,
    ) -> Union[HistoryEntry, Stream, Iterator[CreateCompletionStreamResponse]]:
        """
        Processes a prompt and saves the history entry.

        If the prompt contained a command, the command is executed,
        but the history entry is not saved.

        Parameters
        ----------
        prompt: str
            User request received by server
        db : Database
            Database used for obtaining context
        use_console_status : bool
            Whether to use `rich.Console` status
        stream : bool
            Yields the answer iteratively in chunks
        raw : bool
            Generates answer without any additional context
        user_id : UserId
            ID of the user who provided the prompt

        Returns
        -------
        Union[HistoryEntry, Stream, Iterator[CreateCompletionStreamResponse]]
            Response of the model
        """
        if self.command_handler and self.command_handler.is_system_command(
            prompt
        ):
            return HistoryEntry(response=self.command_handler.handle(prompt))

        if use_console_status and not stream:
            msg = "Generating response\n"
            console_status = self.console.status(msg)
            console_status.__enter__()

        start_time = time.time()

        # Retrieve context if needed

        str_context = []
        paragraph_ids = []
        query = prompt

        keywords = (
            self.chat_model.extract_keywords(prompt) if db.filtering else {}
        )

        if db.lightrag:
            context_prompt, paragraphs = db.graph_query(
                prompt, self.id, keywords
            )
            paragraph_ids = [p.par_id for p in paragraphs]
            if context_prompt:
                prompt = context_prompt
        elif not raw:
            paragraphs, query_scores, paragraph_ids = db.query(
                prompt, self.max_context_entries, self.id, keywords=keywords
            )
            str_context = [p.format() for p in paragraphs]

        retrieval_time = time.time() - start_time
        inference_time = time.time()

        # Get LLM response

        response, summary, request = self.chat_model.generate(
            prompt,
            context=str_context,
            history=None if self.without_history else iter(self.history),
            raw=db.lightrag or raw,
            stream=stream,
        )
        if isinstance(response, Iterator):
            # If request was made from web UI, return the generator
            if user_id is not LOCAL_ID:
                history_entry = HistoryEntry(
                    response="",
                    reasoning="",
                    prompt=query,
                    full_prompt=request,
                    context=str_context,
                    paragraphs=paragraphs,
                )
                self.history.add_entry(history_entry)
                return self._update_history_on_stream_end(
                    response, history_entry, db, user_id, paragraph_ids
                )

            # Otherwise process the stream
            response_text = ""
            for chunk in response:
                if isinstance(chunk, dict):
                    if "content" in chunk["choices"][0]["delta"]:
                        text = chunk["choices"][0]["delta"]["content"]
                        print(text, end="")
                        response_text += text
                else:
                    text = chunk.choices[0].delta.content
                    print(text, end="")
                    response_text += text
        else:
            response_text = response

        llm_processing_time = time.time() - inference_time

        response_scores = db.retriever.rank.rank_paragraphs(
            paragraphs, response_text
        )
        if db.lightrag:
            query_scores = db.retriever.rank.rank_paragraphs(paragraphs, query)
        ranked_paragraphs = [
            RankedParagraph.from_sourced(p, q, r)
            for p, q, r in zip(paragraphs, query_scores, response_scores)
        ]

        total_time = time.time() - start_time

        # Update history

        if summary:
            self.history.forget()
        history_entry = HistoryEntry(
            response=summary if summary else response_text,
            reasoning="",
            prompt=prompt,
            full_prompt=request,
            context=str_context,
            paragraphs=ranked_paragraphs,
            retrieval_time=retrieval_time,
            llm_processing_time=llm_processing_time,
            total_time=total_time,
        )
        self.history.add_entry(history_entry)
        db.add_history_entry(
            chat_id=self.id,
            user_id=user_id,
            history_entry=history_entry,
            summary=summary,
            paragraph_ids=paragraph_ids,
            query_scores=query_scores,
            response_scores=response_scores,
        )

        if use_console_status and not stream:
            console_status.__exit__(None, None, None)

        return history_entry

    def _update_history_on_stream_end(
        self,
        stream: Union[Stream, Iterator[CreateCompletionStreamResponse]],
        history_entry: HistoryEntry,
        db: Database,
        user_id: UserId,
        paragraph_ids: list[int],
    ) -> Iterator[CreateCompletionStreamResponse]:
        """
        Wraps a response stream, accumulating the full response text.

        Once the stream ends, the accumulated text is saved to the
        history entry and the database.

        Parameters
        ----------
        stream : Union[Stream, Iterator[CreateCompletionStreamResponse]]
            Stream of response chunks
        history_entry : HistoryEntry
            History entry with empty response to be updated
        db : Database
            Database used for saving the full response
        user_id : UserId
            ID of the user providing the prompt
        paragraph_ids: list[int]
            Paragraphs based on which the response was generated

        Yields
        ------
        CreateCompletionStreamResponse
            Response chunks from the stream
        """
        response_text = ""
        try:
            for chunk in stream:
                if isinstance(chunk, dict):
                    if "content" in chunk["choices"][0]["delta"]:
                        response_text += chunk["choices"][0]["delta"][
                            "content"
                        ]
                elif chunk.choices and chunk.choices[0].delta.content:
                    response_text += chunk.choices[0].delta.content
                yield chunk
        finally:
            if response_text:
                history_entry.response = response_text

        if history_entry.paragraphs:
            query_scores = db.retriever.rank.rank_paragraphs(
                history_entry.paragraphs, history_entry.prompt
            )
            response_scores = db.retriever.rank.rank_paragraphs(
                history_entry.paragraphs, response_text
            )
            ranked_paragraphs = [
                RankedParagraph.from_sourced(
                    paragraph=p, query_score=q, response_score=r
                )
                for p, q, r in zip(
                    history_entry.paragraphs, query_scores, response_scores
                )
            ]
            db.add_history_entry(
                chat_id=self.id,
                user_id=user_id,
                history_entry=history_entry,
                summary="",
                paragraph_ids=paragraph_ids,
                query_scores=query_scores,
                response_scores=response_scores,
            )

            references = {}
            for paragraph in sorted(
                ranked_paragraphs, key=lambda p: p.query_score, reverse=True
            ):
                reference = {
                    "headings": paragraph.headings,
                    "query_score": paragraph.query_score,
                    "response_score": paragraph.response_score,
                    "page": paragraph.page,
                    "bbox": paragraph.bbox.model_dump()
                    if paragraph.bbox
                    else {},
                }

                if paragraph.doc_id in references:
                    references[paragraph.doc_id]["references"].append(
                        reference
                    )
                else:
                    references[paragraph.doc_id] = {
                        "references": [reference],
                        "components": db.get_document_components(
                            paragraph.doc_id
                        ),
                    }

            yield references
        else:
            db.add_history_entry(
                chat_id=self.id,
                user_id=user_id,
                history_entry=history_entry,
                summary="",
                paragraph_ids=[],
                query_scores=[],
                response_scores=[],
            )
            yield {}

    def process_image(
        self,
        db: Database,
        path: str,
        prompt: Optional[str] = "",
        user_id: UserId = LOCAL_ID,
    ) -> HistoryEntry:
        """
        Processes a request containing an image.

        Parameters
        ----------
        db : Database
            Database storing history entries
        path: str
            Path to the image for multi-modal processing
        prompt: Optional[str]
            Prompt that will be passed to the model along with an image
        user_id : UserId
            ID of the user who provided the prompt

        Returns
        -------
        HistoryEntry
            Response of the model
        """
        if not self.chat_model.vision:
            return HistoryEntry(
                response="Sorry, the model you are using does not have"
                + " vision capabilities.",
                prompt=prompt,
            )

        response = self.chat_model.process_image(path, prompt)

        history_entry = HistoryEntry(
            response=response,
            prompt=prompt,
        )
        self.history.add_entry(history_entry)
        db.add_history_entry(
            chat_id=self.id,
            user_id=user_id,
            history_entry=history_entry,
            summary="",
            paragraph_ids=[],
            query_scores=[],
            response_scores=[],
        )
        return history_entry

    def iter_question(
        self, prepared_questions: Optional[List[str]] = None
    ) -> Iterator[Optional[str]]:
        """
        Normalizes and returns questions.

        Either by managing prepared_questions or by retrieving them from input.

        Parameters
        ----------
        prepared_questions : Optional[List[str]]
            List of questions to answer and exit.
            If None, user will have to provide them.

        Yields
        ------
        Optional[str]
            Received questions with None at the end
        """
        if prepared_questions:
            for question in prepared_questions:
                self.print_to_console(f"{self.prompt_prefix} {question}")
                yield question
            yield None
        else:
            while True:
                yield self.console.input(f"{self.prompt_prefix} ")

    def format_paragraph_lines(self, span: Tuple[int, int]) -> str:
        """
        Creates a string with span range and text within span.

        Parameters
        ----------
        span: Tuple[int, int]
            Range of text to return from the paragraph

        Returns
        -------
        str
            text with span and contained text
        """
        return (
            f"s {span[0]}-{span[1]}" if span[0] != span[1] else f" {span[0]}"
        )

    def print_markdown_table(self, table: str) -> None:
        """
        Render a markdown table to a `rich` console.

        As `rich` packages does NOT support rendering a Markdown table,
        this functions handles this rendering. First, it create `rich`
        table, adds proper number of columns, and successively fills
        rows with the data.

        Parameters
        ----------
        table : str
            Markdown code containing a table.
        """
        from rich.table import Table

        rich_table = Table()

        lines = table.split("\n\n")
        lines = [
            line.strip()
            for line in lines
            if line.count("---") == 0 and line.strip() != ""
        ]

        if not lines:
            self.console.print(table)
            return

        # Extract headers, create columns
        first_line = lines[0]
        for column in first_line.split("|"):
            column_title = column.strip()
            if column_title != "":
                rich_table.add_column(column_title)

        # Extract rows
        for row in lines[1:]:
            row_content = []
            for column in row.split("|"):
                content = column.strip()
                if content != "":
                    row_content.append(content)

            rich_table.add_row(*row_content)

        self.console.print(rich_table)

    def extract_markdown_table(self, text: str) -> str | None:
        """
        Extract a first occurrence of Markdown code responsible with a table.

        Parameters
        ----------
        text : str
            Text in Markdown.

        Returns
        -------
        str | None
            None if no table is available. Otherwise, Markdown with table.
        """
        table_regex = r"(\|.*?\|(?:\s*\n|\s*$))+"
        match = re.search(table_regex, text, re.MULTILINE)
        if match:
            return match.group(0)
        return None

    # FIXME: Add support for disabling rich tables: , rich_tables: bool = True
    def print_to_console(self, text: str | Text):
        """
        Makes sure square brackets are not treated as special characters
        and prints text to console.

        Parameters
        ----------
        text : str | Text
            Text to be printed
        """
        from rich.markdown import Markdown
        from rich.markup import escape

        if isinstance(text, Text):
            content = text.plain
        else:
            content = text

        content = content.replace("\n", "\n\n")

        while content:
            table_code = self.extract_markdown_table(content)

            if table_code:
                # If a table is found, render it
                self.print_markdown_table(table_code)

                # Remove the rendered table from the content
                content = content.replace(table_code, "", 1).strip()
            else:
                if content:  # Ensure there's content to render
                    if not isinstance(text, Text):
                        content = escape(content)

                    md = Markdown(content)
                    self.console.print(md)
                    break  # Exit the loop after rendering text
