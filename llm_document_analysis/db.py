# Copyright (c) 2026 Antmicro <www.antmicro.com>
#
# SPDX-License-Identifier: Apache-2.0


"""
Module containing a `Database`.
"""

from dataclasses import dataclass
from hashlib import md5
from pathlib import Path
from typing import Iterable, Optional, Sequence

from llm_document_analysis.chat.history import (
    HistoryEntry,
)
from llm_document_analysis.config import Config, Configurable
from llm_document_analysis.extract.formats import (
    Document,
    SourcedParagraph,
)
from llm_document_analysis.extract.scraping import parse_file
from llm_document_analysis.retrieval.base import Retriever
from llm_document_analysis.retrieval.light import LightRAGRetriever
from llm_document_analysis.retrieval.simple import SimpleRetriever
from llm_document_analysis.retrieval.storage.base import (
    ChatId,
    DocId,
    DocumentEntry,
    UserId,
)
from llm_document_analysis.retrieval.storage.entry import (
    ChatDocumentInformation,
    ChatDocumentInsertQuery,
    ChatEntry,
    DocumentInsertQuery,
    DocumentInsertQueryWithHash,
)
from llm_document_analysis.retrieval.storage.exception import (
    ChatAlreadyExistsError,
    UserAlreadyExistsError,
)
from llm_document_analysis.retrieval.storage.sqlite import SqliteStorage
from llm_document_analysis.utils.global_types import SourceTypes

LOCAL_ID = "local"


@dataclass()
class DocumentInsertQueryDB(DocumentInsertQuery):
    """
    Query used to insert document into the storage.
    """

    def to_storage_query(self, hash) -> DocumentInsertQueryWithHash:
        return DocumentInsertQueryWithHash(
            path=self.path,
            owner_id=self.owner_id,
            source_type=self.source_type,
            name=self.name,
            tag=self.tag,
            hash=hash,
        )


class Database(Configurable):
    """
    Combination of standard and embedded databases.
    """

    def __init__(
        self,
        location: str = "db",
        lightrag: bool = False,
        filtering: bool = False,
        config: Config | None = None,
    ) -> None:
        """
        Creates `Database` instance.

        Parameters
        ----------
        location : str
            Location of the database
        lightrag : bool
            Determines if LightRAG should be used
            instead of the standard vector database.
        filtering : bool
            Determines if results should be filtered by keywords.
        config : Config | None
            Configuration.
        """
        config = config or Config({})
        self.location = location
        self.lightrag = lightrag
        self.filtering = filtering

        if location == ":memory:":
            sqlite_location = ":memory:"
        else:
            path = Path(location)
            path.mkdir(exist_ok=True)
            sqlite_location = str(path / "document.db")

        self.storage = SqliteStorage(str(sqlite_location))
        self.retriever = SimpleRetriever(
            **({"location": location} | config.get(Retriever)), config=config
        )
        self.config = config

        # Add local user and chat to reserve their IDs
        self.add_user(LOCAL_ID, exist_ok=True)
        self.add_chat(LOCAL_ID, LOCAL_ID, exist_ok=True)

    async def initialize_lightrag(self):
        self.rag = LightRAGRetriever(
            **self.config.get(LightRAGRetriever), config=self.config
        )
        await self.rag.initialize_rag()

    #############
    # Documents #
    #############

    async def add_document(self, query: DocumentInsertQueryDB) -> DocId:
        """
        Adds the document to the database.

        Parameters
        ----------
        query : DocumentInsertQueryDB
            Query with document information

        Returns
        -------
        DocId
            ID of the inserted document
        """
        content = Path(query.path).read_bytes()
        hash = self._hash_document(content)

        exists_hash = self.storage.contains_document_hash(hash)

        if not exists_hash:
            doc = self._parse(Path(query.path), query.source_type)
            query.source_type = doc.source_type
            new_id = self.storage.add_document(
                query=query.to_storage_query(hash)
            )
            if self.lightrag:
                # The LightRAG chunking step inserts the matching
                # paragraphs into the storage
                await self.rag.insert_file(
                    doc, new_id, storage=self.storage, doc_hash=hash
                )
            else:
                self.storage.add_document_paragraphs(
                    hash=hash,
                    paragraphs=doc.entries,
                )
                uuids = self.storage.get_document_sentence_uuids_by_hash(
                    hash=hash
                )
                self.retriever.add_embeddings(doc, uuids)
        else:
            if query.source_type == SourceTypes.AUTO:
                query.source_type = SourceTypes(
                    self.storage.get_document_type_by_hash(hash=hash)
                )
            new_id = self.storage.add_document(
                query=query.to_storage_query(hash)
            )

        return new_id

    def get_document_id(self, query: DocumentInsertQueryDB) -> DocId:
        """
        Queries and returns document's id.

        Parameters
        ----------
        query: DocumentInsertQueryDB
            Query with document information

        Returns
        -------
        DocId
            ID of the document
        """
        content = Path(query.path).read_bytes()
        hash = self._hash_document(content)

        return self.storage.get_document_id(query.to_storage_query(hash))

    async def remove_document(self, doc_id: DocId):
        """
        Removes the document from the database.

        Parameters
        ----------
        doc_id : DocId
            Document ID
        """
        entry = self.storage.get_document_entry(doc_id=doc_id)
        uuids = self.storage.get_document_sentence_uuids_by_hash(
            hash=entry.hash
        )
        self.storage.remove_document(doc_id=doc_id)
        exists_hash = self.storage.contains_document_hash(hash=entry.hash)

        if not exists_hash:
            if self.lightrag:
                await self.rag.remove_file(doc_id)
            else:
                self.retriever.remove_embeddings(uuids)
            self.storage.remove_document_paragraphs(hash=entry.hash)

    async def refresh(
        self,
        doc_id: DocId,
        force: bool = False,
    ):
        """
        Refreshes the document in the database.

        Parameters
        ----------
        doc_id : DocId
            Document ID
        force : bool
            If True, documents are refreshed even if unchanged
        """
        old_document_entry = self.storage.get_document_entry(doc_id=doc_id)
        path = old_document_entry.path
        old_hash = old_document_entry.hash
        source_type = SourceTypes(old_document_entry.source_type)

        new_hash = self._hash_document(Path(path).read_bytes())

        if new_hash != old_hash or force:
            exists_new = self.storage.contains_document_hash(new_hash)
            self.storage.update_document_hash(hash=new_hash, doc_id=doc_id)
            exists_old = self.storage.contains_document_hash(old_hash)

            if not exists_old or force:
                if self.lightrag:
                    await self.rag.remove_file(doc_id)
                else:
                    uuids = self.storage.get_document_sentence_uuids_by_hash(
                        hash=old_hash
                    )
                    self.retriever.remove_embeddings(uuids)
                self.storage.remove_document_paragraphs(hash=old_hash)

            if not exists_new or force:
                doc = self._parse(Path(path), source_type)
                if self.lightrag:
                    # The LightRAG chunking step inserts the matching
                    # paragraphs into the storage
                    await self.rag.insert_file(
                        doc,
                        doc_id,
                        storage=self.storage,
                        doc_hash=new_hash,
                    )
                else:
                    self.storage.add_document_paragraphs(
                        hash=new_hash, paragraphs=doc.entries
                    )
                    uuids = self.storage.get_document_sentence_uuids_by_hash(
                        hash=new_hash
                    )
                    self.retriever.add_embeddings(doc, uuids)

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
        self.storage.share_document(doc_id=doc_id, user_id=user_id)

    def contains_shared_document(self, doc_id: DocId, user_id: UserId) -> bool:
        """
        Checks whether a document was shared with the given user.

        Parameters
        ----------
        doc_id : DocId
            Document ID
        user_id : UserId
            ID of the user the document could have been shared with

        Returns
        -------
        bool
            True if the document was shared with the user
        """
        return self.storage.contains_shared_document(doc_id, user_id)

    def add_component(self, name: str, doc_id: DocId, url: str):
        """
        Adds component associated with the document to the database.

        Parameters
        ----------
        name: str
            Name of the component
        doc_id : DocId
            Document ID
        url : str
            Original URL of the document
        """
        self.storage.add_component(name=name, doc_id=doc_id, url=url)

    def add_payload(self, doc_id: DocId, payload: dict[str, list[str]]):
        """
        Adds payload to all points in the vector database
        from the given document.

        Parameters
        ----------
        doc_id : DocId
            Document ID
        payload: dict[str, list[str]]
            Additional information about document
        """
        document_entry = self.storage.get_document_entry(doc_id=doc_id)
        uuids = self.storage.get_document_sentence_uuids_by_hash(
            hash=document_entry.hash
        )
        self.retriever.add_payload(uuids, payload)

    async def add_metadata(self, doc_name: str, payload: dict[str, list[str]]):
        """
        Adds document metadata. Only used in LightRAG flow.

        Parameters
        ----------
        doc_name : str
            Name of the document file.
        payload: dict[str, list[str]]
            Additional information about document
        """
        await self.rag.add_metadata(doc_name, payload)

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
            Retrieved document entry
        """
        return self.storage.get_document_entry(doc_id=doc_id)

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
        return self.storage.get_component_datasheet(component=component)

    def get_components(self) -> list[tuple[str, str]]:
        """
        Gets a list of components with datasheets in the database.

        Returns
        -------
        list[tuple[str, str]]
            List of component names and datasheet URLs
        """
        return list(self.storage.get_components())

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
        return list(self.storage.get_document_components(doc_id=doc_id))

    #########
    # Users #
    #########

    def add_user(self, user_id: UserId, exist_ok: bool = False):
        """
        Adds user to the storage.

        Parameters
        ----------
        user_id : UserId
            User ID
        exist_ok : bool
            Whether to raise an error if user already exists in the database

        Raises
        ------
        UserAlreadyExistsError
            Raised when the chat is already in the database
            and exist_ok is False.
        """
        try:
            self.storage.add_user(user_id=user_id)
        except UserAlreadyExistsError:
            if not exist_ok:
                raise

    def remove_user(self, user_id: UserId):
        """
        Removes user from the storage.

        Parameters
        ----------
        user_id : UserId
            User ID
        """
        self.storage.remove_user(user_id=user_id)

    def get_user_document_entries(
        self, user_id: UserId
    ) -> Iterable[DocumentEntry]:
        """
        Retrieves document entries of a given user.

        Parameters
        ----------
        user_id : UserId
            User ID

        Returns
        -------
        Iterable[DocumentEntry]
            Retrieved document entries
        """
        return self.storage.get_user_document_entries(user_id=user_id)

    def get_user_tags(self, user_id: UserId) -> Iterable[str]:
        """
        Retrieves document tags of a given user.

        Parameters
        ----------
        user_id : UserId
            User ID

        Returns
        -------
        Iterable[str]
            Retrieved document tags
        """
        return self.storage.get_user_tags(user_id=user_id)

    def get_user_chats(self, user_id: UserId) -> Iterable[ChatEntry]:
        """
        Retrieves chats owned by a given user.

        Parameters
        ----------
        user_id : UserId
            User ID

        Returns
        -------
        Iterable[ChatEntry]
            Retrieved chats
        """
        return self.storage.get_user_chats(user_id=user_id)

    #########
    # Chats #
    #########

    def add_chat(
        self, chat_id: ChatId, creator_id: UserId, exist_ok: bool = False
    ):
        """
        Adds chat to the storage.

        Parameters
        ----------
        chat_id : ChatId
            Chat ID
        creator_id : UserId
            ID of the user that created chat
        exist_ok : bool
            Whether to raise an error if chat already exists

        Raises
        ------
        ChatAlreadyExistsError
            Raised when the chat is already in the database
            and exist_ok is False.
        """
        try:
            self.storage.add_chat(chat_id=chat_id, user_id=creator_id)
        except ChatAlreadyExistsError:
            if not exist_ok:
                raise

    def set_chat_model(self, chat_id: ChatId, model: str):
        """
        Sets the model used in the chat.

        Parameters
        ----------
        chat_id : ChatId
            Chat ID
        model : str
            Name of the model
        """
        self.storage.set_chat_model(chat_id=chat_id, model=model)

    def remove_chat(self, chat_id: ChatId):
        """
        Removes chat from the storage.

        Parameters
        ----------
        chat_id : ChatId
            Chat ID
        """
        self.storage.remove_chat(chat_id=chat_id)

    def join_chat(self, chat_id: ChatId, user_id: UserId):
        """
        Adds user to an already existing chat.

        Parameters
        ----------
        chat_id : ChatId
            Chat ID
        user_id : UserId
            ID of the user joining the chat
        """
        self.storage.join_chat(chat_id=chat_id, user_id=user_id)

    def save_chat(self, chat_id: ChatId, feedback: Optional[bool]):
        """
        Saves chat with user feedback.

        Parameters
        ----------
        chat_id : ChatId
            Chat ID
        feedback: Optional[bool]
            Opinion of the user on chat quality
        """
        self.storage.save_chat(chat_id=chat_id, feedback=feedback)

    def get_saved_chats(self) -> list[dict]:
        """
        Gets a list of chats saved by users.

        Returns
        -------
        list[dict]
            List of chat data with feedback
        """
        return self.storage.get_saved_chats()

    def add_chat_document(self, query: ChatDocumentInsertQuery):
        """
        Adds document to the chat.

        Parameters
        ----------
        query : ChatDocumentInsertQuery
            Entry to insert
        """
        self.storage.add_chat_document(chat_query=query)

    def remove_chat_document(
        self,
        chat_id: ChatId,
        doc_id: Optional[DocId] = None,
        tag: Optional[str] = None,
    ):
        """
        Remove document from the chat.

        Parameters
        ----------
        chat_id : ChatId
            Chat ID
        doc_id : Optional[DocId]
            Document ID
        tag : Optional[str]
            Shared tag of the document
        """
        if tag:
            doc_id = self.storage.get_chat_document_by_tag(
                chat_id=chat_id, tag=tag
            )
        self.storage.remove_chat_document(chat_id=chat_id, doc_id=doc_id)

    def add_chat_context_document(self, chat_id: ChatId, doc_id: DocId):
        """
        Add chat document to the context.

        Parameters
        ----------
        chat_id : ChatId
            Chat ID
        doc_id : DocId
            Document ID
        """
        self.storage.add_chat_context_document(chat_id=chat_id, doc_id=doc_id)

    def remove_chat_context_document(
        self,
        chat_id: ChatId,
        doc_id: Optional[DocId] = None,
        tag: Optional[str] = None,
    ):
        """
        Removes chat document from the context.

        Parameters
        ----------
        chat_id : ChatId
            Chat ID
        doc_id : Optional[DocId]
            Document ID
        tag : Optional[str]
            Shared tag of the document
        """
        if tag:
            doc_id = self.storage.get_chat_document_by_tag(
                chat_id=chat_id, tag=tag
            )
        self.storage.remove_chat_context_document(
            chat_id=chat_id, doc_id=doc_id
        )

    def add_history_entry(
        self,
        chat_id: ChatId,
        user_id: UserId,
        history_entry: HistoryEntry,
        summary: str,
        paragraph_ids: list[int],
        query_scores: list[float],
        response_scores: list[float],
    ) -> int:
        """
        Save a chat history entry to the database.

        Parameters
        ----------
        chat_id : ChatId
            Chat ID
        user_id : UserId
            ID of the user providing the prompt
        history_entry : HistoryEntry
            History entry including prompt and response
        summary : str
            Summarized chat history added as prompt context
        paragraph_ids: list[int]
            Paragraphs based on which the response was generated
        query_scores : list[float]
            Query relevance of each paragraph
        response_scores : list[float]
            Response relevance of each paragraph

        Returns
        -------
        int
            History entry ID
        """
        entry_id = self.storage.add_history_entry(
            chat_id=chat_id,
            user_id=user_id,
            response=history_entry.response,
            prompt=history_entry.prompt,
            summary=summary,
        )

        for par_id, q_score, r_score in zip(
            paragraph_ids, query_scores, response_scores
        ):
            self.storage.add_paragraph_entry(
                history_entry_id=entry_id,
                paragraph_id=par_id,
                query_score=q_score,
                response_score=r_score,
            )

        return entry_id

    def update_history_entry(self, entry_id: int, response: str):
        """
        Update the response of a saved chat history entry.

        Parameters
        ----------
        entry_id : int
            ID of the history entry
        response : str
            Full response generated by LLM
        """
        self.storage.update_history_entry(entry_id=entry_id, response=response)

    def get_chat_entry(self, chat_id: ChatId) -> ChatEntry:
        """
        Retrieve chat entry.

        Parameters
        ----------
        chat_id : ChatId
            Chat ID

        Returns
        -------
        ChatEntry
            Retrieved chat entry
        """
        return self.storage.get_chat_entry(chat_id=chat_id)

    def get_chat_context(self, chat_id: ChatId) -> Iterable[str]:
        """
        Retrieves UUIDs of document sentences that are in the context of the
        chat.

        Parameters
        ----------
        chat_id : ChatId
            Chat ID

        Returns
        -------
        Iterable[str]
            Retrieved sentence UUIDs
        """
        return self.storage.get_chat_context(chat_id=chat_id)

    def get_chat_documents_information(
        self, chat_id: ChatId
    ) -> Iterable[ChatDocumentInformation]:
        """
        Retrieves information about chat documents.

        Parameters
        ----------
        chat_id : ChatId
            Chat ID

        Returns
        -------
        Iterable[ChatDocumentInformation]
            Retrieved chat document entries
        """
        return self.storage.get_chat_documents_information(chat_id=chat_id)

    def get_chat_tags(self, chat_id: ChatId) -> Iterable[str]:
        """
        Retrieves document chat tags.

        Parameters
        ----------
        chat_id : ChatId
            Chat ID

        Returns
        -------
        Iterable[str]
            Retrieved document tags
        """
        return self.storage.get_chat_tags(chat_id=chat_id)

    def get_chat_document(self, chat_id: ChatId, doc_id: DocId) -> Document:
        """
        Retrieves document content.

        Parameters
        ----------
        chat_id : ChatId
            Chat ID
        doc_id : DocId
            Document ID

        Returns
        -------
        Document
            Retrieved document content
        """
        return self.storage.get_chat_document(chat_id=chat_id, doc_id=doc_id)

    def get_chat_history_entries(
        self, chat_id: ChatId, user_id: Optional[UserId] = None
    ) -> Iterable[HistoryEntry]:
        """
        Retrieves history entries from a given chat.

        Parameters
        ----------
        chat_id : ChatId
            Chat ID
        user_id : Optional[UserId]
            When provided, sources referencing documents uploaded
            by multiple users are attributed to this user's own copy
            (if one exists)

        Returns
        -------
        Iterable[HistoryEntry]
            Prompts and responses in the chat
        """
        ids, entries = self.storage.get_chat_history_entries(chat_id=chat_id)
        for id, entry in zip(ids, entries):
            entry.paragraphs = self.storage.get_history_entry_paragraphs(
                entry_id=id, user_id=user_id, chat_id=chat_id
            )
        return entries

    #############
    # Retrieval #
    #############

    def query(
        self,
        text: str,
        limit: int,
        chat_id: str,
        before: int = 3,
        after: int = 3,
        keywords: dict[str, list[str]] = {},
    ) -> tuple[Iterable[SourcedParagraph], Sequence[float], Sequence[int]]:
        """
        Looks up relevant paragraphs for the given text.

        Parameters
        ----------
        text : str
            Text used for search
            database.
        limit : int
            Number of relevant paragraphs to fetch
        chat_id : str
            Client ID
        before : int
            Number of sentences before the selected one to fetch
        after : int
            Number of sentences after the selected one to fetch
        keywords: dict[str, list[str]]
            Keywords to use for filtering

        Returns
        -------
        tuple[Iterable[SourcedParagraph], Sequence[float], Sequence[int]]
            Sorted list of paragraphs by their proximity to the query,
            their scores and IDs
        """
        return self.retriever.query(
            storage=self.storage,
            text=text,
            limit=limit,
            chat_id=chat_id,
            before=before,
            after=after,
            keywords=keywords,
        )

    async def graph_query(
        self,
        text: str,
        chat_id: str,
        keywords: dict[str, list[str]] = {},
    ) -> tuple[str, list[SourcedParagraph]]:
        """
        Creates prompt for the model based on context
        extracted from the graph database.

        Parameters
        ----------
        text : str
            Query text
        chat_id : str
            Client ID
        keywords: dict[str, list[str]]
            Keywords to use for filtering

        Returns
        -------
        tuple[str, list[SourcedParagraph]]
            Prompt to pass to the model and a list of paragraphs
        """
        ids = self.storage.get_chat_context_document_ids(chat_id=chat_id)
        documents = [str(id) for id in list(ids)]

        return await self.rag.query(
            text, documents, keywords, storage=self.storage
        )

    def _hash_document(self, content: bytes) -> str:
        """
        Hash the document's content and source type.

        Parameters
        ----------
        content : bytes
            Content of the file

        Returns
        -------
        str
            Hash of the document
        """
        return md5(content).hexdigest()

    def _parse(
        self,
        path: Path,
        source_type: SourceTypes,
    ) -> Document:
        """
        Wraps the parsing function from `scraping` module.

        Retrieves source_type from the database if not indicated, and reads
        the file if content is not passed.

        Parameters
        ----------
        path : Path
            Path to the file
        source_type : SourceTypes
            Type of the file

        Returns
        -------
        Document
            Parsed document
        """
        return parse_file(str(path), source_type, config=self.config)

    @classmethod
    def config_name(cls):
        return "database"
