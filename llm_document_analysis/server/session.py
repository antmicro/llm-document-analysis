# Copyright (c) 2026 Antmicro <www.antmicro.com>
#
# SPDX-License-Identifier: Apache-2.0


"""
Module with session management.
"""
from __future__ import annotations

from typing import TYPE_CHECKING, Any, AsyncIterator, Iterable, Optional, Union

from llm_document_analysis.chat.chat import Chat
from llm_document_analysis.chat.commands.command_handler import CommandHandler
from llm_document_analysis.chat.history import (
    History,
    HistoryEntry,
)
from llm_document_analysis.chat.llms.base import ChatModel
from llm_document_analysis.chat.llms.openai import OpenAIChat
from llm_document_analysis.config import Config
from llm_document_analysis.db import Database, DocumentInsertQueryDB
from llm_document_analysis.retrieval.storage.entry import (
    ChatDocumentInformation,
    ChatDocumentInsertQuery,
    ChatEntry,
    ChatId,
    DocId,
    DocumentEntry,
    UserId,
)
from llm_document_analysis.retrieval.storage.exception import (
    ChatAlreadyExistsError,
    ChatNotFoundError,
    UserAlreadyExistsError,
)
from llm_document_analysis.utils.global_types import SourceTypes
from llm_document_analysis.utils.logger import Logger
from llm_document_analysis.website.message_types import (
    Capabilities,
)

if TYPE_CHECKING:
    from llama_cpp.llama_types import CreateCompletionStreamResponse


class PermissionError(Exception):
    """
    Exception raised a user has no rights to perform a certain action.
    """

    ...


class Session:
    """
    Class for storing session data and processing requests.
    """

    def __init__(
        self,
        db: Database,
        id: str,
        user_id: UserId,
        config: Config | None = None,
    ):
        """
        Creates user session.

        Parameters
        ----------
        db : Database
            Database of documents
        id : str
            Session ID
        user_id : UserId
            Creator Id
        config : Config | None
            Configuration
        """
        self.chat_mapping: dict[str, Chat] = {}
        self.db = db
        self.id = id
        self.user_id = user_id

        self.exception = None
        self.trace = None

        self.config = config or Config({})

        try:
            self.db.add_user(user_id)
        except UserAlreadyExistsError:
            Logger.warning("User already exists")

    def is_cli(self) -> bool:
        """
        Checks whether the session is used from command line interface.

        Returns
        -------
        bool
            True if the session is used from command line interface.
        """
        return self.user_id == "local"

    #########
    # Chats #
    #########

    def new_chat(
        self,
        chat_model: ChatModel,
        without_history: bool = False,
        id: str | None = None,
        web_ui: bool = True,
        streaming: bool = False,
    ) -> Chat:
        """
        Creates new chat and adds it to the database.

        Parameters
        ----------
        chat_model : ChatModel
            Chat Model
        without_history : bool
            Whether chat should track history
        id : str | None
            Chat ID, generated if None
        web_ui : bool
            Whether chat is in web UI or CLI mode
        streaming : bool
            Whether the response should be printed iteratively in chunks

        Returns
        -------
        Chat
            Created chat
        """
        if streaming and not chat_model.streaming:
            Logger.warning(
                "Streaming is not supported for this model."
                + " The response will be visible after"
                + " model inference is complete."
            )
            streaming = False

        new_chat = Chat(
            chat_model,
            without_history=without_history,
            id=id,
            streaming=streaming,
        )
        new_chat.set_command_handler(
            CommandHandler(
                self,
                new_chat.id,
                web_ui=web_ui,
                **self.config.get(CommandHandler),
            )
        )

        try:
            self.db.add_chat(new_chat.id, self.user_id)
        except ChatAlreadyExistsError:
            Logger.warning("Chat already exists")
            model = self.db.get_chat_entry(new_chat.id).model
            if model and type(chat_model) is OpenAIChat:
                chat_model.switch_model(model)

        new_chat.set_chat_history(self.db)

        if new_chat.id not in self.chat_mapping:
            self.chat_mapping[new_chat.id] = new_chat
        return new_chat

    def remove_chat(self, chat_id: ChatId):
        """
        Removes chat from the database.

        Parameters
        ----------
        chat_id : ChatId
            Chat to remove

        Raises
        ------
        ChatNotFoundError
            Raised if a user is not a creator of a chat
        """
        if self.db.get_chat_entry(chat_id).creator_id != self.user_id:
            raise ChatNotFoundError("Remove chat")

        if chat_id in self.chat_mapping:
            self.chat_mapping.pop(chat_id)

        self.db.remove_chat(chat_id)

    def switch_model(self, chat_id: ChatId, model: str):
        """
        Switches the model used to generate responses.

        Parameters
        ----------
        chat_id : ChatId
            Chat ID
        model : str
            Name of the model

        Raises
        ------
        ValueError
            Raised when the model is not OpenAI API
        """
        if type(self.chat_mapping[chat_id].chat_model) is not OpenAIChat:
            raise ValueError(
                "Switching models is only possible in Open AI API"
            )

        self.chat_mapping[chat_id].chat_model.switch_model(model)
        self.db.set_chat_model(chat_id, model)

    def get_model(self, chat_id: ChatId) -> Optional[str]:
        """
        Gets the name of the model used in the chat.

        Parameters
        ----------
        chat_id : ChatId
            Chat ID

        Returns
        -------
        Optional[str]
            Name of the model
        """
        chat = self._ensure_chat(chat_id, self.get_model.__qualname__)
        if type(chat.chat_model) is not OpenAIChat:
            return None
        return chat.chat_model.model

    def save_chat_feedback(self, chat_id: ChatId, feedback: Optional[bool]):
        """
        Saves chat with user feedback.

        Parameters
        ----------
        chat_id : ChatId
            Chat ID
        feedback: Optional[bool]
            Opinion of the user on chat quality
        """
        self.db.save_chat(chat_id, feedback)

    def add_to_chat(
        self, chat_id: ChatId, doc_id: DocId, context: bool = True
    ):
        """
        Adds document to chat.

        Parameters
        ----------
        chat_id : ChatId
            Chat ID
        doc_id : DocId
            Document ID
        context : bool
            Whether document should be added to context
        """
        self._ensure_chat_access(chat_id, self.add_to_chat.__qualname__)
        self.db.add_chat_document(
            ChatDocumentInsertQuery(
                doc_id=doc_id,
                chat_id=chat_id,
                added_by=self.user_id,
                context=context,
            )
        )

    def remove_from_chat(
        self,
        chat_id: ChatId,
        doc_id: Optional[DocId] = None,
        tag: Optional[str] = None,
    ):
        """
        Removes document from the chat.

        Parameters
        ----------
        chat_id : ChatId
            Chat ID
        doc_id : Optional[DocId]
            Document ID
        tag : Optional[str]
            Shared tag of the document
        """
        self._ensure_chat_access(chat_id, self.remove_from_chat.__qualname__)
        self.db.remove_chat_document(chat_id, doc_id=doc_id, tag=tag)

    def add_to_context(self, chat_id: ChatId, doc_id: DocId):
        """
        Adds new document to chat context.

        Parameters
        ----------
        chat_id : ChatId
            Chat ID
        doc_id : DocId
            Document ID
        """
        self._ensure_chat_access(chat_id, self.add_to_context.__qualname__)
        self.db.add_chat_context_document(chat_id, doc_id)

    def remove_from_context(
        self,
        chat_id: ChatId,
        doc_id: Optional[DocId] = None,
        tag: Optional[str] = None,
    ):
        """
        Removes document from chat context.

        Parameters
        ----------
        chat_id : ChatId
            Chat ID
        doc_id : Optional[DocId]
            Document ID
        tag : Optional[str]
            Shared tag of the document
        """
        self._ensure_chat_access(
            chat_id, self.remove_from_context.__qualname__
        )
        self.db.remove_chat_context_document(chat_id, doc_id=doc_id, tag=tag)

    def add_local_docs(self, chat_id: ChatId):
        """
        Adds documents with local owner to chat context.

        Parameters
        ----------
        chat_id : ChatId
            Chat Id
        """
        docs = self.db.get_user_document_entries("local")
        for doc in docs:
            self.add_to_chat(chat_id, doc.id)

    def get_chat_document_entries(
        self, chat_id: ChatId
    ) -> Iterable[ChatDocumentInformation]:
        """
        Retrieves chat document entries.

        Parameters
        ----------
        chat_id : ChatId
            Chat ID

        Returns
        -------
        Iterable[ChatDocumentInformation]
            Retrieved chat document entries
        """
        self._ensure_chat_access(
            chat_id, self.get_chat_document_entries.__qualname__
        )
        return self.db.get_chat_documents_information(chat_id)

    def get_chat_tags(self, chat_id: ChatId) -> Iterable[str]:
        """
        Retrieves chat document tags.

        Parameters
        ----------
        chat_id : ChatId
            Chat ID

        Returns
        -------
        Iterable[str]
            Retrieved document tags
        """
        self._ensure_chat_access(chat_id, self.get_user_tags.__qualname__)
        return self.db.get_chat_tags(chat_id)

    def export_chat_history(self, chat_id: ChatId) -> Any:
        """
        Export chat history.

        Parameters
        ----------
        chat_id : ChatId
            Chat ID

        Returns
        -------
        Any
            Object containing chat history.
        """
        chat = self._ensure_chat(chat_id, self.process.__qualname__)

        data = {}

        data["model"] = chat.chat_model.model_path

        history = self.get_history(chat_id)
        data["history"] = [
            {
                "prompt": entry.prompt,
                "response": entry.response,
                "paragraphs": [
                    {
                        "source": paragraph.source,
                        "headings": paragraph.headings,
                    }
                    for paragraph in entry.paragraphs or []
                ],
            }
            for entry in history
        ]

        return data

    ############
    # Chatting #
    ############

    async def process(
        self,
        chat_id: ChatId,
        prompt: str,
        stream: bool = False,
        raw: bool = False,
    ) -> Union[HistoryEntry, AsyncIterator["CreateCompletionStreamResponse"]]:
        """
        Processes a request.

        Parameters
        ----------
        chat_id : ChatId
            Chat ID
        prompt: str
            User request received by server
        stream : bool
            Yields the answer iteratively in chunks
        raw : bool
            Generates answer without any additional context

        Returns
        -------
        Union[HistoryEntry, AsyncIterator[CreateCompletionStreamResponse]]
            Response of the model
        """
        chat = self._ensure_chat(chat_id, self.process.__qualname__)
        return await chat.process(
            prompt,
            self.db,
            use_console_status=False,
            stream=stream,
            raw=raw,
            user_id=self.user_id,
        )

    def check_capabilities(self, chat_id: ChatId) -> Capabilities:
        """
        Checks the capabilities of the loaded model.

        Parameters
        ----------
        chat_id : ChatId
            Chat ID

        Returns
        -------
        Capabilities
            Capabilities of the currently loaded model
        """
        chat = self._ensure_chat(chat_id, self.process.__qualname__)
        return Capabilities(
            streaming=chat.chat_model.streaming, vision=chat.chat_model.vision
        )

    def process_image(
        self,
        chat_id: ChatId,
        path: str,
        prompt: Optional[str] = "",
    ) -> HistoryEntry:
        """
        Processes a request containing an image.

        Parameters
        ----------
        chat_id : ChatId
            Chat ID
        path: str
            Path to the image for multi-modal processing
        prompt: Optional[str]
            Prompt that will be passed to the model along with an image

        Returns
        -------
        HistoryEntry
            Response of the model
        """
        chat = self._ensure_chat(chat_id, self.process.__qualname__)
        return chat.process_image(
            self.db,
            path=path,
            prompt=prompt,
            user_id=self.user_id,
        )

    def toggle_direct(self, chat_id: ChatId) -> str:
        """
        Toggle processing raw input for a given chat.

        Parameters
        ----------
        chat_id : ChatId
            Chat ID

        Returns
        -------
        str
            Response of the command
        """
        chat = self._ensure_chat(chat_id, self.toggle_direct.__qualname__)
        if chat.process_raw:
            chat.process_raw = False
            return "From now on, input will be wrapped with a template"
        else:
            chat.process_raw = True
            return "From now on, raw input will be passed the model"

    #############
    # Documents #
    #############

    async def add_to_database(
        self,
        path: str,
        source_type: SourceTypes,
        name: str,
        tag: str = "",
    ) -> DocId:
        """
        Adds new document to the database.

        Parameters
        ----------
        path : str
            Path to the document
        source_type : SourceTypes
            Source type of the document
        name : str
            Name of the document
        tag : str
            Tag of the document


        Returns
        -------
        DocId
            ID of the created document
        """
        return await self.db.add_document(
            DocumentInsertQueryDB(
                path=path,
                name=name,
                source_type=source_type,
                tag=tag,
                owner_id=self.user_id,
            )
        )

    def get_document_id(
        self,
        path: str,
        source_type: SourceTypes,
        name: str,
        tag: str = "",
    ) -> DocId:
        """
        Queries and returns document's id.

        Parameters
        ----------
        path : str
            Path to the document
        source_type : SourceTypes
            Source type of the document
        name : str
            Name of the document
        tag : str
            Tag of the document

        Returns
        -------
        DocId
            ID of the document
        """
        return self.db.get_document_id(
            DocumentInsertQueryDB(
                path=path,
                name=name,
                source_type=source_type,
                tag=tag,
                owner_id=self.user_id,
            )
        )

    async def refresh(self, doc_id: DocId, force: bool = False):
        """
        Refreshes a single document in session context.

        Parameters
        ----------
        doc_id : DocId
        force: bool
            If True, documents are refreshed even if unchanged
        """
        await self.db.refresh(doc_id, force)

    async def remove_from_database(self, doc_id: DocId):
        """
        Removes document entries from the database.

        Parameters
        ----------
        doc_id : DocId
            Document ID

        Raises
        ------
        PermissionError
            Raised when a user is not an owner of the document
        """
        if self.db.get_document_entry(doc_id).owner_id != self.user_id:
            raise PermissionError("Remove from user")
        await self.db.remove_document(doc_id)

    def share_document(self, doc_id: DocId, user_id: UserId):
        """
        Grants user access to a shared document.

        Parameters
        ----------
        doc_id : DocId
            Document ID
        user_id : UserId
            User ID
        """
        self.db.share_document(doc_id, user_id)

    def get_document_entry(self, doc_id: DocId) -> DocumentEntry:
        """
        Retrieves document entry.

        Parameters
        ----------
        doc_id : DocId
            Document ID

        Returns
        -------
        DocumentEntry
            Retrieved entry
        """
        return self.db.get_document_entry(doc_id)

    def can_view_document(self, doc_id: DocId) -> bool:
        """
        Checks whether the user is allowed to view the document.

        Parameters
        ----------
        doc_id : DocId
            Document ID

        Returns
        -------
        bool
            True if the document is owned by or shared with the user
        """
        entry = self.db.get_document_entry(doc_id)
        if entry.owner_id == self.user_id:
            return True
        return self.db.contains_shared_document(doc_id, self.user_id)

    def get_component_datasheet(self, component: str) -> DocId:
        """
        Retrieves document ID associated with the given component.

        Parameters
        ----------
        component : str
            Name of the component

        Returns
        -------
        DocId
            Document ID
        """
        return self.db.get_component_datasheet(component)

    def get_document_components(self, doc_id: DocId) -> list[str]:
        """
        Gets a list of components associated with the given document.

        Parameters
        ----------
        doc_id : DocId
            Document ID

        Returns
        -------
        list[str]
            List of components
        """
        return self.db.get_document_components(doc_id)

    #########
    # Users #
    #########

    def get_user_tags(self) -> Iterable[str]:
        """
        Retrieves user document tags.

        Returns
        -------
        Iterable[str]
            Retrieved document tags
        """
        return self.db.get_user_tags(self.user_id)

    def get_user_chats(self) -> Iterable[ChatEntry]:
        """
        Retrieves user chats.

        Returns
        -------
        Iterable[ChatEntry]
            Chats owned by the user
        """
        return self.db.get_user_chats(self.user_id)

    ###########
    # History #
    ###########

    def get_history(self, chat_id: ChatId) -> History:
        """
        Returns history of the given chat.

        Parameters
        ----------
        chat_id : ChatId
            Chat ID

        Returns
        -------
        History
            History of the chat
        """
        return self._ensure_chat(
            chat_id, self.get_history.__qualname__
        ).history

    def get_database_history(self, chat_id: ChatId) -> Iterable[HistoryEntry]:
        """
        Returns history of the given chat stored in the database.

        Parameters
        ----------
        chat_id : ChatId
            Chat ID

        Returns
        -------
        Iterable[HistoryEntry]
            Prompts and responses in the chat
        """
        return self.db.get_chat_history_entries(
            chat_id=chat_id, user_id=self.user_id
        )

    def clear(self, chat_id: ChatId):
        """
        Clears chat history.

        Parameters
        ----------
        chat_id : ChatId
            Chat ID
        """
        self._ensure_chat(chat_id, self.clear.__qualname__).history.forget()

    #########
    # Other #
    #########

    def save_exception(self, exception: str, trace: str):
        """
        Stores description and stack trace of past exception.

        Parameters
        ----------
        exception: str
            Exception description
        trace: str
            Full exception stack trace
        """
        self.exception = exception
        self.trace = trace

    def _ensure_chat(self, chat_id: ChatId, msg: str) -> Chat:
        """
        Verifies whether a chat is attached to a session.

        Parameters
        ----------
        chat_id : ChatId
            Chat ID
        msg : str
            Error message if the chat is not attached

        Returns
        -------
        Chat
            Verified chat

        Raises
        ------
        ValueError
            Raised when chat is not attached to the session
        """
        if chat_id not in self.chat_mapping:
            msg = f"Failed to access the chat while calling {msg}(...)"
            raise ValueError(msg)
        return self.chat_mapping[chat_id]

    def _ensure_chat_access(self, chat_id: ChatId, msg: str):
        """
        Verifies whether a user has access to a chat.

        Parameters
        ----------
        chat_id : ChatId
            Chat ID
        msg : str
            Error message if user has no access

        Raises
        ------
        PermissionError
            Raised when the user has no access
        """
        # TODO (achmutov): Introduce shared access
        if self.db.get_chat_entry(chat_id).creator_id != self.user_id:
            raise PermissionError(
                f"Chat access permission denied during this event: {msg}"
            )
