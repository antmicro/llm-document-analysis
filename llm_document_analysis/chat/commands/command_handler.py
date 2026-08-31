# Copyright (c) 2026 Antmicro <www.antmicro.com>
#
# SPDX-License-Identifier: Apache-2.0


"""
Module for working with commands in the interactive mode.
"""

import inspect
import re
import shlex
import tempfile
from collections import defaultdict
from contextlib import nullcontext, redirect_stdout
from functools import wraps
from io import StringIO
from pathlib import Path
from typing import (
    TYPE_CHECKING,
    Annotated,
    Any,
    Callable,
    Dict,
    Iterable,
    List,
    Optional,
    Tuple,
    Union,
)

import yaml
from click import UsageError
from typer.main import get_command, get_command_from_info

from llm_document_analysis.chat.commands.templates import (
    EXCEPTION_TEMPLATE,
    HELP_TEMPLATE,
    LIST_TEMPLATE,
    QUERY_TEMPLATE,
    STATS_TEMPLATE,
)
from llm_document_analysis.chat.commands.utils import Indices, indices_option
from llm_document_analysis.config import Configurable
from llm_document_analysis.extract.formats import (
    ParserException,
    RankedParagraph,
)
from llm_document_analysis.extract.scraping import (
    download_files,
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
from llm_document_analysis.utils.typer_parse_docstring import parse_docstring

if TYPE_CHECKING:
    from llm_document_analysis.chat.chat import Chat
    from llm_document_analysis.server.session import Session


from typer import BadParameter, Typer

COMMANDS = {}


class CommandHandler(Configurable):
    """
    Class for handling system commands.
    """

    def __init__(
        self,
        session: "Session",
        chat_id: ChatId,
        prefix: str = "!",
        web_ui: bool = True,
        whitelist: list[str] | None = None,
        blacklist: list[str] | None = None,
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
        whitelist: list[str] | None
            Command whitelist, if None all are allowed
        blacklist: list[str] | None
            Command blacklist, if None, None are prohibited
        """
        self.session = session
        self.chat_id = chat_id
        self.prefix = prefix
        self.web_ui = web_ui

        self.whitelist = whitelist
        self.blacklist = blacklist

        Logger.info(f"Command whitelist: {self.whitelist or 'All allowed'}")
        Logger.info(
            f"Command blacklist: {self.blacklist or 'None prohibited'}"
        )

        self.app = Typer(
            context_settings={"help_option_names": ["-h", "--help"]},
            add_completion=False,
            rich_markup_mode=None,
        )

        # Bind self to the registered commands
        for name, (func, typer_args, typer_kwargs) in COMMANDS.items():
            func = parse_docstring(func)

            if not self.is_command_allowed(name):
                continue

            # Copy function signature
            @wraps(func)
            def copy(*args, **kwargs):
                pass

            # Remove self from signature
            signature = inspect.signature(copy)
            params = dict(signature._parameters)
            del params["self"]
            signature._parameters = params
            copy.__signature__ = signature

            @self.app.command(*typer_args, **typer_kwargs)
            @wraps(copy)
            # Bind self and name to the function namespace
            def _(*args, __self=self, __name=name, **kwargs):
                return getattr(__self, __name)(*args, **kwargs)

    @staticmethod
    def register_command(*typer_args: Tuple, **typer_kwargs: Dict) -> Callable:
        """
        Wraps and registers an interactive command.

        Parameters
        ----------
        *typer_args : Tuple
            Positional arguments that are passed directly to
            `typer.Typer.command`
        **typer_kwargs : Dict
            Keyword arguments that are passed directly to
            `typer.Typer.command`

        Returns
        -------
        Callable
            The input function
        """

        def wrapper(func):
            COMMANDS[func.__name__] = (func, typer_args, typer_kwargs)
            return func

        return wrapper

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

    def is_command_allowed(self, command: str) -> bool:
        # Typer renames functions snake_case to kebab-case, we want to match
        # for both of them.
        a, b = command, command.replace("_", "-")
        if self.whitelist is not None:
            for v in self.whitelist:
                if a == v or b == v:
                    break
            else:
                return False
        if self.blacklist is not None:
            for v in self.blacklist:
                if a == v or b == v:
                    return False
        return True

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

        input_list = shlex.split(command)

        if not self.is_command_allowed(input_list[0]):
            return f"Command not recognised: {input_list[0]}"

        try:
            command = get_command(self.app)
            if "-h" in prompt or "--help" in prompt:
                result = StringIO()
                cli = self.session.is_cli()
                with (nullcontext if cli else redirect_stdout)(result):
                    command.main(
                        input_list, standalone_mode=False, prog_name=""
                    )
                return "" if cli else f"```text\n{result.getvalue()}\n```"
            result = command.main(
                input_list, standalone_mode=False, prog_name=""
            )
            return result or "Done!"
        except (BadParameter, UsageError) as ex:
            return str(ex)

    def unwrap_document_id(self, method: Callable, msg: Optional[str] = None):
        mapped_entries = {
            entry.document.path: entry for entry in self.get_entries()
        }

        def processor(source: str, data: Dict):
            if not (doc_info := mapped_entries.get(source)):
                raise DocumentNotFoundError(path=source)
            assert doc_info.document.id is not None
            method(doc_info.document.id, data)
            if msg:
                data[(0, msg)].append(source)

        return processor

    def process_documents(
        self,
        processor: Callable[[str, Dict], Any],
        sources: Optional[Iterable[Union[str, Path]]] = None,
        download: Optional[bool] = False,
    ) -> str:
        """
        Iterates over a list of documents and processes them.

        Parameters
        ----------
        processor : Callable[[str, Dict], Any]
            Function that processes each document
        sources: Optional[Iterable[Union[str, Path]]]
            Documents to process. If not provided, all chat documents are taken
            into account
        download: Optional[bool]
            Treat sources as URLs.

        Returns
        -------
        str
            Response of the command
        """
        from tqdm import tqdm

        data = defaultdict(list)

        download_dir = None

        if not sources:
            sources = map(lambda x: x.document.path, self.get_entries())
        elif download:
            download_dir = tempfile.TemporaryDirectory()
            downloaded = download_files(sources, download_dir.name)
            sources = map(str, downloaded)
        else:
            sources = map(str, expand_patterns(sources))

        for source in tqdm(sources):
            try:
                processor(source, data)
            except DocumentAlreadyInContextError:
                msg = "Already in context"
                Logger.warning(f"{msg}: {source}")
                data[(10, msg)].append(source)
            except DocumentAlreadyNotInContextError:
                msg = "Already not in context"
                Logger.warning(f"msg: {source}")
                data[(20, msg)].append(source)
            except ParserException as ex:
                Logger.warning(ex)
                data[(30, "Failed to parse")].append(source)
            except DocumentNotFoundError:
                Logger.warning(f"No such document: {source}")
                data[40, "Not found"].append(source)
            except (FileNotFoundError, IsADirectoryError):
                Logger.warning(f"No such file: {source}")
                data[40, "Not found"].append(source)
            except ValueError as ex:
                Logger.warning(f"Unexpected error with {source}: {ex}")

        if download_dir:
            download_dir.cleanup()

        return "\n".join(
            f"{key}: {value}" for ((_, key), value) in sorted(data.items())
        )

    @register_command()
    def ctx_document_add(
        self,
        sources: List[str],
        download: Optional[bool] = False,
    ) -> str:
        """
        Adds new document to the current analysis.

        Parameters
        ----------
        sources : List[str]
            Documents to add
        download: Optional[bool]
            Treat sources as URLs and download them before processing

        Returns
        -------
        str
            Response of the command
        """
        return self.process_documents(
            self.unwrap_document_id(
                lambda doc_id, _: self.session.add_to_context(
                    self.chat.id, doc_id
                ),
                "Added to context",
            ),
            sources,
            download,
        )

    @register_command()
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

            def processor(doc_id, _):
                self.session.remove_from_chat(self.chat.id, doc_id)
                self.session.remove_from_database(doc_id)

            msg = "Removed from database"
        else:

            def processor(doc_id, _):
                self.session.remove_from_context(self.chat.id, doc_id)

            msg = "Removed from context"

        return self.process_documents(
            self.unwrap_document_id(processor, msg),
            sources,
        )

    @register_command()
    def document_add(
        self,
        sources: List[str],
        sources_type: Optional[SourceTypes] = SourceTypes.AUTO,
        tag: str = "",
        force: bool = False,
        context: bool = True,
        download: Optional[bool] = False,
    ) -> str:
        """
        Adds new document to the database and context.

        Parameters
        ----------
        sources : List[str]
            Documents to add
        sources_type : Optional[SourceTypes]
            Type of the document
        tag : str
            Tag of the document
        force : bool
            Whether to update existing documents
        context : bool
            Whether to add documents to context
        download: Optional[bool]
            Treat sources as URLs and download them before processing

        Returns
        -------
        str
            Response of the command
        """

        def processor(source: str, data: Dict):
            try:
                doc_id = self.session.add_to_database(
                    path=str(source),
                    source_type=sources_type,
                    tag=tag,
                    name=source,
                )
                self.session.add_to_chat(
                    doc_id=doc_id,
                    chat_id=self.chat.id,
                    context=context,
                )
                data[(0, "Added")].append(source)
            except DocumentAlreadyExistsError as ex:
                if force:
                    assert ex.id is not None
                    self.session.refresh(ex.id)
                    data[(1, "Refreshed")].append(source)
                else:
                    Logger.warning(
                        f"Document already exists in the database: {source}"
                    )
                    data[(50, "Existed")].append(source)

        return self.process_documents(processor, sources, download)

    @register_command()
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
            self.unwrap_document_id(
                lambda doc_id, _: self.session.refresh(doc_id, force),
                "Refreshed documents",
            ),
            sources,
        )

    @register_command()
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

    @register_command()
    def help(self) -> str:
        """
        Help function for commands.

        Returns
        -------
        str
            Help text
        """
        from jinja2 import Template

        commands = [
            get_command_from_info(
                info, pretty_exceptions_short=False, rich_markup_mode=None
            )
            for info in self.app.registered_commands
            if self.is_command_allowed(info.name or "")
        ]
        return Template(HELP_TEMPLATE).render({"commands": commands})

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

    @register_command()
    def print_paragraph(
        self, indices: Annotated[Optional[Indices], indices_option] = None
    ) -> str:
        """
        Prints paragraphs that were looked up by the model relevant to
        the last prompt. All paragraphs are printed by default.

        Parameters
        ----------
        indices : Annotated[Optional[Indices], indices_option]
            Optional indices of paragraphs if only specific paragraphs
            are needed

        Returns
        -------
        str
            Formatted list of paragraphs with content
        """
        history_entry = self.session.get_history(self.chat_id).last()
        if not history_entry or not (paragraphs := history_entry.paragraphs):
            return "**No recent paragraphs.**"

        index_range = range(1, len(paragraphs) + 1)
        if not indices:
            indices = index_range
        else:
            if wrong := next(
                filter(lambda x: x not in index_range, indices), None
            ):
                return f"**Wrong paragraph index: {wrong}**"

        paragraphs = [paragraphs[i - 1] for i in indices]

        formatted_paragraphs = []
        for p in paragraphs:
            sentences = "\n".join(p.sentences)
            sentences = self.remove_myst_directives(sentences)

            if self.web_ui:
                title = (
                    f"---\n### <a onclick=\"requestFile('{p.source}');\">"
                    + f"{p.filename}</a> "
                )
            else:
                title = f"---\n### {p.filename} > "

            formatted = " > ".join(p.headings)
            if isinstance(p, RankedParagraph):
                formatted += f" ({p.format_q_score()}) ({p.format_r_score()})"
            formatted += f"\n\n{sentences}"
            formatted_paragraphs.append(title + formatted)

        return "\n\n".join(formatted_paragraphs)

    @register_command()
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
        from jinja2 import Template

        documents = list(self.get_entries())

        if sort:
            documents = sorted(documents, key=lambda x: x.document.path)
        if reverse:
            documents = list(reversed(documents))
        in_context = [
            document_information.document
            for document_information in documents
            if document_information.chat.context
        ]

        if not documents:
            return "**No documents loaded.**\n"

        if context_only:
            if not in_context:
                return "**Context is empty.**\n"

            return "\n".join(map(lambda x: f"* {x.path}", in_context))

        not_in_context = [
            document_information.document
            for document_information in documents
            if not document_information.chat.context
        ]

        docs = {
            "In context": in_context,
            "Not in context": not_in_context,
        }
        return Template(LIST_TEMPLATE).render({"docs": docs})

    @register_command()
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
        from jinja2 import Template

        history_entry = self.session.get_history(self.chat_id).last()
        return Template(QUERY_TEMPLATE).render(
            {"entry": history_entry, "brief": brief}
        )

    @register_command()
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
            return self.session.process(
                chat_id=self.chat_id, prompt=query, raw=True
            ).response

        return "If you would like to ask a question, provide it with --query"

    @register_command()
    def get_template(self) -> str:
        """
        Prints the query template of the used model.
        """
        return f"```{self.chat.chat_model.get_template()}```"

    @register_command()
    def stats(self) -> str:
        """
        Prints information about the processing time of the last query.
        """
        from jinja2 import Template

        history_entry = self.session.get_history(self.chat_id).last()
        return Template(STATS_TEMPLATE).render({"entry": history_entry})

    @register_command()
    def print_full_error(self) -> str:
        """
        Print the full stack trace of a past exception.
        """
        from jinja2 import Template

        return Template(EXCEPTION_TEMPLATE).render({"session": self.session})

    @register_command()
    def image(
        self,
        path: str,
        prompt: Optional[str] = "",
    ) -> str:
        """
        Analyze an image.

        Parameters
        ----------
        path: str
            Path to the image for multi-modal processing
        prompt: Optional[str]
            Prompt that will be passed to the model along with an image

        Returns
        -------
        str
            Response of the command
        """
        return self.session.process_image(
            self.chat.id, path=path, prompt=prompt
        ).response

    @register_command()
    def export(self, path: str) -> str:
        """
        Save the current chat to YAML file.

        Parameters
        ----------
        path: str
            Path to the target file

        Returns
        -------
        str
            Response of the command
        """
        data = {}
        data["model"] = self.chat.chat_model.model_path

        history = self.session.get_history(self.chat_id)
        data["history"] = [
            {
                "prompt": entry.prompt,
                "response": entry.response,
                "paragraphs": [
                    {
                        "source": paragraph.source,
                        "headings": paragraph.headings,
                    }
                    for paragraph in entry.paragraphs
                ]
                if entry.paragraphs
                else [],
            }
            for entry in history
        ]

        documents = list(self.get_entries())
        data["documents"] = [
            document_information.document.path
            for document_information in documents
            if document_information.chat.context
        ]

        with open(path, "w", encoding="utf-8") as f:
            yaml.dump(
                data,
                f,
                default_flow_style=False,
                sort_keys=False,
                allow_unicode=True,
            )

        return f"Saved chat history to {path}"

    def get_entries(self) -> Iterable[ChatDocumentInformation]:
        """
        Returns all entries for a current user.

        Returns
        -------
        Iterable[ChatDocumentInformation]
            Retrieved chat document entries
        """
        return self.session.get_chat_document_entries(self.chat.id)

    @property
    def chat(self) -> "Chat":
        return self.session._ensure_chat(self.chat_id, "CommandHandler.chat")

    @classmethod
    def config_name(cls):
        return "command_handler"
