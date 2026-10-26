# Copyright (c) 2026 Antmicro <www.antmicro.com>
#
# SPDX-License-Identifier: Apache-2.0


"""
Module with session mapping.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, AsyncIterator, Iterable, Optional, Union

from llm_document_analysis.chat.chat import Chat
from llm_document_analysis.chat.history import HistoryEntry
from llm_document_analysis.chat.llms.model_registry import (
    init_model_from_config,
)
from llm_document_analysis.chat.llms.openai import OpenAIChat
from llm_document_analysis.config import Config
from llm_document_analysis.db import Database
from llm_document_analysis.extract.scraping import ensure_nltk_corpus
from llm_document_analysis.retrieval.storage.entry import (
    ChatDocumentInformation,
    ChatEntry,
    ChatId,
    DocId,
    DocumentEntry,
    UserId,
)
from llm_document_analysis.server.session import Session
from llm_document_analysis.utils.global_types import SourceTypes
from llm_document_analysis.website.message_types import (
    Capabilities,
)

if TYPE_CHECKING:
    from llama_cpp.llama_types import CreateCompletionStreamResponse


class SessionManager:
    """
    Class for mapping session IDs to data.
    """

    def __init__(self):
        """
        Creates empty dictionary.
        """
        self.session_mapping: dict[str, Session] = {}
        self.db = None
        self.chat_model = None
        self.llm_model_name = None

    #########
    # State #
    #########

    async def prepare_model(
        self,
        llm_model_name: str,
        config: Config,
    ):
        """
        Prepares the LLM for all sessions to use.
        Called when the first session is initialized.

        Parameters
        ----------
        llm_model_name : str
            Name of the model
        config : Config
            Configuration.
        """
        # Initialize model
        self.llm_model_name = llm_model_name
        self.config = config

        self.db = Database(**config.get(Database), config=config)
        if self.db.lightrag:
            await self.db.initialize_lightrag()

        llm = init_model_from_config(llm_model_name, config)

        ensure_nltk_corpus()
        self.chat_model = llm
        self.chat_model.prepare_model()

    def get_components(self) -> list[tuple[str, str]]:
        """
        Gets a list of components in the database.
        Called after initial setup.

        Returns
        -------
        list[tuple[str, str]]
            List of component names and datasheet URLs

        Raises
        ------
        ValueError
            Raised if manager is not initialized
        """
        if self.db is None:
            raise ValueError("Trying to use uninitialized database")
        return self.db.get_components()

    async def get_models(self) -> list[str]:
        """
        Gets a list of available models.

        Returns
        -------
        list[str]
            List of models

        Raises
        ------
        ValueError
            Raised when session ID is not in dictionary
        """
        if self.chat_model is None:
            raise ValueError("Model has not been initialized")

        if type(self.chat_model) is not OpenAIChat:
            return []

        return await self.chat_model.get_models()

    def reload(self):
        """
        Reloads chat and retriever models.
        """
        if self.chat_model is None or self.db is None:  # noqa: E501
            msg = "Trying to reload the model which has not been initialized"
            raise ValueError(msg)

        self.db.retriever.unload()
        self.chat_model.unload()

        self.db.retriever.load()
        self.chat_model.prepare_model()

    ############
    # Sessions #
    ############

    def new_session(self, id: str, user_id: UserId):
        """
        Starts a new session.

        Parameters
        ----------
        id: str
            Session ID
        user_id : UserId
            User ID

        Raises
        ------
        ValueError
            Raised if manager is not initialized
        """
        if self.db is None:
            raise ValueError(
                "Trying to create new session with uninitialized database"
            )

        if not self.exists(id):
            self.session_mapping[id] = Session(
                db=self.db,
                id=id,
                user_id=user_id,
                config=self.config,
            )

    def save_exception(self, id: str, exception: str, trace: str):
        """
        Stores description and stack trace of past exception.

        Parameters
        ----------
        id: str
            Session ID
        exception: str
            Exception description
        trace: str
            Full exception stack trace
        """
        self.session_mapping[id].save_exception(exception, trace)

    def exists(self, id: str) -> bool:
        """
        Checks if session ID is in dictionary.

        Parameters
        ----------
        id: str
            Session ID

        Returns
        -------
        bool
            Whether session exists or not
        """
        return id in self.session_mapping

    def close(self, id: str):
        """
        Closes a session.

        Parameters
        ----------
        id: str
            Session ID
        """
        # Remove session id from dictionary
        del self.session_mapping[id]

    #############
    # Documents #
    #############

    async def add_to_database(
        self,
        id: str,
        path: str,
        source_type: SourceTypes,
        tag: str,
        name: str,
    ) -> DocId:
        """
        Adds new document to the database.

        Parameters
        ----------
        id : str
            Session ID
        path : str
            Path to the document
        source_type : SourceTypes
            Source type of the document
        tag : str
            Tag of the document
        name : str
            Name of the document

        Returns
        -------
        DocId
            ID of the inserted document
        """
        return await self.session_mapping[id].add_to_database(
            path,
            source_type,
            name,
            tag,
        )

    def get_document_id(
        self, id: str, path: str, source_type: SourceTypes, tag: str, name: str
    ) -> DocId:
        """
        Queries and returns document's id.

        Parameters
        ----------
        id : str
            Session ID
        path : str
            Path to the document
        source_type : SourceTypes
            Source type of the document
        tag : str
            Tag of the document
        name : str
            Name of the document

        Returns
        -------
        DocId
            ID of the document
        """
        return self.session_mapping[id].get_document_id(
            path, source_type, name, tag
        )

    async def remove_from_database(self, id: str, doc_id: DocId):
        """
        Removes document entries from the database.

        Parameters
        ----------
        id : str
            Session ID
        doc_id: DocId
            Document ID
        """
        await self.session_mapping[id].remove_from_database(doc_id)

    async def refresh(self, id: str, doc_id: DocId):
        """
        Refreshes existing document in the context.

        Parameters
        ----------
        id : str
            Session ID
        doc_id : DocId
            Document ID
        """
        await self.session_mapping[id].refresh(doc_id)

    def share_document(self, id: str, doc_id: DocId, user_id: UserId):
        """
        Grants user access to a shared document.

        Parameters
        ----------
        id : str
            Session ID
        doc_id : DocId
            Document ID
        user_id : UserId
            User ID
        """
        self.session_mapping[id].share_document(doc_id, user_id)

    def get_document_entry(self, id: str, doc_id: DocId) -> DocumentEntry:
        """
        Retrieves document entry from the database.

        Parameters
        ----------
        id : str
            Session ID
        doc_id : DocId
            Document ID

        Returns
        -------
        DocumentEntry
            Retrieved entry
        """
        return self.session_mapping[id].get_document_entry(doc_id)

    def can_view_document(self, id: str, doc_id: DocId) -> bool:
        """
        Checks whether the user is allowed to view the document.

        Parameters
        ----------
        id : str
            Session ID
        doc_id : DocId
            Document ID

        Returns
        -------
        bool
            True if the document is owned by or shared with the user
        """
        return self.session_mapping[id].can_view_document(doc_id)

    def get_component_datasheet(self, id: str, component: str) -> DocId:
        """
        Retrieves document ID associated with the given component.

        Parameters
        ----------
        id : str
            Session ID
        component : str
            Name of the component

        Returns
        -------
        DocId
            Document ID
        """
        return self.session_mapping[id].get_component_datasheet(component)

    def get_document_components(self, id: str, doc_id: DocId) -> list[str]:
        """
        Gets a list of components associated with the given document.

        Parameters
        ----------
        id : str
            Session ID
        doc_id : DocId
            Document ID

        Returns
        -------
        list[str]
            List of components
        """
        return self.session_mapping[id].get_document_components(doc_id)

    #########
    # Users #
    #########

    def get_user_tags(self, id: str) -> Iterable[str]:
        """
        Retrieves user tags.

        Parameters
        ----------
        id : str
            Session ID

        Returns
        -------
        Iterable[str]
            Retrieved document tags
        """
        return self.session_mapping[id].get_user_tags()

    def get_user_chats(self, id: str) -> Iterable[ChatEntry]:
        """
        Retrieves user chats.

        Parameters
        ----------
        id : str
            Session ID

        Returns
        -------
        Iterable[ChatEntry]
            Chats owned by the user
        """
        return self.session_mapping[id].get_user_chats()

    #########
    # Chats #
    #########

    def new_chat(self, id: str, chat_id: Optional[ChatId] = None) -> Chat:
        """
        Creates new chat in a session.

        Parameters
        ----------
        id : str
            Session ID
        chat_id : Optional[ChatId]
            Chat ID

        Returns
        -------
        Chat
            Created chat

        Raises
        ------
        ValueError
            Raised if manager is not initialized
        """
        if self.chat_model is None:
            msg = "Trying to create chat without uninitialized model"
            raise ValueError(msg)

        if type(self.chat_model) is OpenAIChat:
            llm = init_model_from_config(self.llm_model_name, self.config)
            chat_model = llm
            chat_model.prepare_model()
        else:
            chat_model = self.chat_model

        return self.session_mapping[id].new_chat(
            chat_model=chat_model, id=chat_id
        )

    def remove_chat(self, id: str, chat_id: ChatId):
        """
        Removes chat from the session.

        Parameters
        ----------
        id : str
            Session ID
        chat_id : ChatId
            Chat ID
        """
        self.session_mapping[id].remove_chat(chat_id)

    def switch_model(self, id: str, chat_id: ChatId, model: str):
        """
        Switches the model used to generate responses.

        Parameters
        ----------
        id : str
            Session ID
        chat_id : ChatId
            Chat ID
        model : str
            Name of the model
        """
        self.session_mapping[id].switch_model(chat_id, model)

    def get_model(self, id: str, chat_id: ChatId) -> Optional[str]:
        """
        Gets the name of the model used in the chat.

        Parameters
        ----------
        id : str
            Session ID
        chat_id : ChatId
            Chat ID

        Returns
        -------
        Optional[str]
            Name of the model
        """
        return self.session_mapping[id].get_model(chat_id)

    def save_chat_feedback(
        self, id: str, chat_id: ChatId, feedback: Optional[bool]
    ):
        """
        Saves chat with user feedback.

        Parameters
        ----------
        id : str
            Session ID
        chat_id : ChatId
            Chat ID
        feedback: Optional[bool]
            Opinion of the user on chat quality
        """
        self.session_mapping[id].save_chat_feedback(chat_id, feedback)

    def add_to_chat(
        self, id: str, chat_id: ChatId, doc_id: DocId, context: bool = True
    ):
        """
        Adds document to the session chat.

        Parameters
        ----------
        id : str
            Session ID
        chat_id : ChatId
            Chat ID
        doc_id : DocId
            Document ID
        context : bool
            Whether document should be added to context
        """
        self.session_mapping[id].add_to_chat(chat_id, doc_id, context)

    def remove_from_chat(
        self,
        id: str,
        chat_id: ChatId,
        doc_id: Optional[DocId] = None,
        tag: Optional[str] = None,
    ):
        """
        Removes document from the session chat.

        Parameters
        ----------
        id : str
            Session ID
        chat_id : ChatId
            Chat ID
        doc_id : Optional[DocId]
            Document ID
        tag : Optional[str]
            Shared tag of the document
        """
        self.session_mapping[id].remove_from_chat(
            chat_id, doc_id=doc_id, tag=tag
        )

    def add_to_context(self, id: str, chat_id: ChatId, doc_id: DocId):
        """
        Adds new document to the context.

        Parameters
        ----------
        id : str
            Session ID
        chat_id : ChatId
            Chat ID
        doc_id : DocId
            Document ID
        """
        self.session_mapping[id].add_to_context(chat_id, doc_id)

    def remove_from_context(
        self,
        id: str,
        chat_id: ChatId,
        doc_id: Optional[DocId] = None,
        tag: Optional[str] = None,
    ):
        """
        Removes sentences, headings and paragraphs from the
        database and deletes corresponding entries in the
        vector database.

        Parameters
        ----------
        id : str
            Session ID
        chat_id : ChatId
            Chat ID
        doc_id : Optional[DocId]
            Document ID
        tag : Optional[str]
            Shared tag of the document
        """
        self.session_mapping[id].remove_from_context(
            chat_id, doc_id=doc_id, tag=tag
        )

    def add_local_docs(self, id: str, chat_id: ChatId):
        """
        Adds documents with local owner to chat context.

        Parameters
        ----------
        id : str
            Session ID
        chat_id : ChatId
            Chat Id
        """
        self.session_mapping[id].add_local_docs(chat_id)

    def get_chat_document_entries(
        self, id: str, chat_id: ChatId
    ) -> Iterable[ChatDocumentInformation]:
        """
        Retrieves chat entries from the database.

        Parameters
        ----------
        id : str
            Session ID
        chat_id : ChatId
            Chat ID

        Returns
        -------
        Iterable[ChatDocumentInformation]
            Retrieved chat document entries
        """
        return self.session_mapping[id].get_chat_document_entries(chat_id)

    def get_chat_tags(self, id: str, chat_id: ChatId) -> Iterable[str]:
        """
        Retrieves chat tags.

        Parameters
        ----------
        id : str
            Session ID
        chat_id : ChatId
            Chat ID

        Returns
        -------
        Iterable[str]
            Retrieved document tags

        Raises
        ------
        ValueError
            Raised if manager is not initialized
        """
        if self.db is None:
            msg = "Trying to get chat tags with uninitialized database"
            raise ValueError(msg)
        return self.session_mapping[id].get_chat_tags(chat_id)

    def export_chat_history(self, id: str, chat_id: ChatId) -> Any:
        """
        Export chat history.

        Parameters
        ----------
        id : str
            Session ID
        chat_id : ChatId
            Chat ID

        Returns
        -------
        Any
            Object containing chat history.
        """
        return self.session_mapping[id].export_chat_history(chat_id)

    def get_chat_history(
        self, id: str, chat_id: ChatId
    ) -> Iterable[HistoryEntry]:
        """
        Gets history of the provided chat.

        Parameters
        ----------
        id : str
            Session ID
        chat_id: ChatId
            Chat ID

        Returns
        -------
        Iterable[HistoryEntry]
            History of the provided chat
        """
        return self.session_mapping[id].get_database_history(chat_id)

    ############
    # Chatting #
    ############

    async def request(
        self, id: str, chat_id: ChatId, content: str, stream: bool = False
    ) -> Union[HistoryEntry, AsyncIterator["CreateCompletionStreamResponse"]]:
        """
        Assigns an incoming query to a chat.
        This method should be called in worker_main.

        Parameters
        ----------
        id: str
            Session ID
        chat_id : ChatId
            Chat ID
        content: str
            User request received by server
        stream : bool
            Yields the answer iteratively in chunks

        Returns
        -------
        Union[HistoryEntry, AsyncIterator[CreateCompletionStreamResponse]]
            Response and information about used paragraphs to be displayed

        Raises
        ------
        ValueError
            Raised when session ID is not in dictionary
        """
        # Check if session ID is mapped
        if id not in self.session_mapping:
            msg = f"Session '{id}' does not exist"
            raise ValueError(msg)

        # Call function processing request
        return await self.session_mapping[id].process(
            chat_id, content, stream=stream
        )

    def check_capabilities(self, id: str, chat_id: ChatId) -> Capabilities:
        """
        Checks the capabilities of the loaded model.

        Parameters
        ----------
        id: str
            Session ID
        chat_id : ChatId
            Chat ID

        Returns
        -------
        Capabilities
            Capabilities of the currently loaded model

        Raises
        ------
        ValueError
            Raised when session ID is not in dictionary
        """
        # Check if session ID is mapped
        if id not in self.session_mapping:
            msg = f"Session '{id}' does not exist"
            raise ValueError(msg)

        # Call function processing request
        return self.session_mapping[id].check_capabilities(chat_id)

    def request_image(
        self,
        id: str,
        chat_id: ChatId,
        path: str,
        prompt: Optional[str] = "",
    ) -> HistoryEntry:
        """
        Assigns an incoming image query to a chat.

        Parameters
        ----------
        id: str
            Session ID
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

        Raises
        ------
        ValueError
            Raised when session ID is not in dictionary
        """
        # Check if session ID is mapped
        if id not in self.session_mapping:
            msg = f"Session '{id}' does not exist"
            raise ValueError(msg)

        # Call function processing request
        return self.session_mapping[id].process_image(
            chat_id, path=path, prompt=prompt
        )
