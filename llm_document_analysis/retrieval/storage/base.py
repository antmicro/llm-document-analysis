# Copyright (c) 2026 Antmicro <www.antmicro.com>
#
# SPDX-License-Identifier: Apache-2.0


"""
Module with abstract class definition for document storage wrappers.
"""

from abc import ABC, abstractmethod
from typing import Iterable, Optional

from llm_document_analysis.chat.history import HistoryEntry
from llm_document_analysis.extract.formats import (
    Paragraph,
    RankedParagraph,
    SourcedParagraph,
)
from llm_document_analysis.retrieval.storage.entry import (
    ChatDocumentEntry,
    ChatDocumentInformation,
    ChatDocumentInsertQuery,
    ChatEntry,
    ChatId,
    DocId,
    DocumentEntry,
    DocumentInsertQueryWithHash,
    ParagraphId,
    UserId,
)


class Storage(ABC):
    """
    Abstract class representing document storage.
    """

    def __init__(self, location: str) -> None:
        self.location = location

    #############
    # Documents #
    #############

    @abstractmethod
    def add_document(self, query: DocumentInsertQueryWithHash) -> DocId:
        """
        Adds document to the storage.

        Parameters
        ----------
        query : DocumentInsertQueryWithHash
            Query with document information

        Returns
        -------
        DocId
            ID of the inserted document
        """
        ...

    @abstractmethod
    def remove_document(self, doc_id: DocId):
        """
        Removes document from the storage.

        Parameters
        ----------
        doc_id : DocId
            Document ID
        """
        ...

    @abstractmethod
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
        ...

    @abstractmethod
    def add_document_paragraphs(
        self, hash: str, paragraphs: Iterable[Paragraph]
    ) -> list[ParagraphId]:
        """
        Adds paragraphs to the storage that correspond to the given document
        hash.

        Parameters
        ----------
        hash : str
            Hash of the document
        paragraphs : Iterable[Paragraph]
            Paragraphs to add

        Returns
        -------
        list[ParagraphId]
            IDs of the inserted paragraphs
        """
        ...

    @abstractmethod
    def remove_document_paragraphs(self, hash: str):
        """
        Removes paragraphs that correspond to the given document hash.

        Parameters
        ----------
        hash : str
            Hash of the document
        """
        ...

    @abstractmethod
    def update_document_hash(self, hash: str, doc_id: DocId):
        """
        Updates hash of the document.

        Parameters
        ----------
        hash : str
            New hash
        doc_id : DocId
            Document to update
        """
        ...

    @abstractmethod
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
        ...

    @abstractmethod
    def get_document_type_by_hash(self, hash: str) -> str:
        """
        Retrieves document source type.

        The assumption is that there is no collision, especially with documents
        with different source types.

        Parameters
        ----------
        hash : str
            Document hash

        Returns
        -------
        str
            Retrieved document source type
        """
        ...

    @abstractmethod
    def get_document_sentence_uuids_by_hash(self, hash: str) -> Iterable[str]:
        """
        Retrieves UUIDs of sentences that correspond to a given document hash.

        Parameters
        ----------
        hash : str
            Document hash

        Returns
        -------
        Iterable[str]
            UUIDs of the retrieved sentences
        """
        ...

    @abstractmethod
    def get_document_paragraphs_by_hash(
        self, hash: str
    ) -> list[SourcedParagraph]:
        """
        Retrieves a document's paragraphs, with content, page and
        bounding box.

        The entries are returned in the order in which the paragraphs were
        added to the storage.

        Parameters
        ----------
        hash : str
            Document hash

        Returns
        -------
        list[SourcedParagraph]
            Paragraphs of the document
        """
        ...

    @abstractmethod
    def get_paragraph_sentence_uuids(
        self, par_id: ParagraphId
    ) -> Iterable[str]:
        """
        Retrieves UUIDs of sentences that correspond to a given paragraph ID.

        Parameters
        ----------
        par_id : ParagraphId
            Paragraph ID

        Returns
        -------
        Iterable[str]
            UUIDs of the retrieved sentences
        """
        ...

    @abstractmethod
    def get_paragraph_document(self, par_id: ParagraphId) -> str:
        """
        Returns the document hash of a given paragraph ID.

        Parameters
        ----------
        par_id : ParagraphId
            Paragraph ID

        Returns
        -------
        str
            Hash of the document that the paragraph belongs to
        """
        ...

    @abstractmethod
    def contains_document_hash(self, hash: str) -> bool:
        """
        Checks whether the document hash is in the storage.

        Parameters
        ----------
        hash : str
            Document hash

        Returns
        -------
        bool
            True if hash is in the storage
        """
        ...

    @abstractmethod
    def contains_document(self, doc_id: DocId) -> bool:
        """
        Checks whether the document is in the storage.

        Parameters
        ----------
        doc_id : DocId
            Document ID

        Returns
        -------
        bool
            True if document is in the storage
        """
        ...

    #########
    # Users #
    #########

    @abstractmethod
    def add_user(self, user_id: UserId):
        """
        Adds user to the storage.

        Parameters
        ----------
        user_id : UserId
            User ID
        """
        ...

    @abstractmethod
    def remove_user(self, user_id: UserId):
        """
        Removes user from the storage.

        Parameters
        ----------
        user_id : UserId
            User ID
        """
        ...

    @abstractmethod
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
        ...

    @abstractmethod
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
        ...

    @abstractmethod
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
        ...

    @abstractmethod
    def contains_user(self, user_id: UserId) -> bool:
        """
        Checks whether the user is in the storage.

        Parameters
        ----------
        user_id : UserId
            User ID

        Returns
        -------
        bool
            True if the user is in the storage
        """
        ...

    #########
    # Chats #
    #########

    @abstractmethod
    def add_chat(self, chat_id: ChatId, user_id: UserId):
        """
        Adds chat to the storage.

        Parameters
        ----------
        chat_id : ChatId
            Chat ID
        user_id : UserId
            ID of the user that created chat
        """
        ...

    @abstractmethod
    def remove_chat(self, chat_id: ChatId):
        """
        Removes chat from the storage.

        Parameters
        ----------
        chat_id : ChatId
            Chat ID
        """
        ...

    @abstractmethod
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
        ...

    @abstractmethod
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
        ...

    @abstractmethod
    def add_chat_document(self, chat_query: ChatDocumentInsertQuery):
        """
        Adds document to the chat.

        Parameters
        ----------
        chat_query : ChatDocumentInsertQuery
            Entry to insert
        """
        ...

    @abstractmethod
    def remove_chat_document(self, chat_id: ChatId, doc_id: DocId):
        """
        Remove document from the chat.

        Parameters
        ----------
        chat_id : ChatId
            Chat ID
        doc_id : DocId
            Document ID
        """
        ...

    @abstractmethod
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
        ...

    @abstractmethod
    def remove_chat_context_document(self, chat_id: ChatId, doc_id: DocId):
        """
        Removes chat document from the context.

        Parameters
        ----------
        chat_id : ChatId
            Chat ID
        doc_id : DocId
            Document ID
        """
        ...

    @abstractmethod
    def add_history_entry(
        self,
        chat_id: ChatId,
        user_id: UserId,
        response: str,
        prompt: str,
        summary: str,
    ) -> int:
        """
        Save a chat history entry to the database.

        Parameters
        ----------
        chat_id : ChatId
            Chat ID
        user_id : UserId
            ID of the user providing the prompt
        response : str
            Response generated by LLM
        prompt : str
            Question asked by user
        summary : str
            Summarized chat history added as prompt context

        Returns
        -------
        int
            History entry ID
        """
        ...

    @abstractmethod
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
        ...

    @abstractmethod
    def add_paragraph_entry(
        self,
        history_entry_id: int,
        paragraph_id: int,
        query_score: float,
        response_score: float,
    ):
        """
        Associate a paragraph with a history entry.

        Parameters
        ----------
        history_entry_id : int
            ID of the history entry
        paragraph_id : int
            ID of the paragraph
        query_score : float
            How relevant the paragraph is to the query
        response_score : float
            How relevant the paragraph is to the response
        """
        ...

    @abstractmethod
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
        ...

    @abstractmethod
    def get_chat_document_entry(
        self, chat_id: ChatId, doc_id: DocId
    ) -> ChatDocumentEntry:
        """
        Retrieve chat document entry by document ID.

        Parameters
        ----------
        chat_id : ChatId
            Chat ID
        doc_id : DocId
            Document ID

        Returns
        -------
        ChatDocumentEntry
            Retrieved chat document entry
        """
        ...

    @abstractmethod
    def get_chat_document_by_tag(self, chat_id: ChatId, tag: str) -> DocId:
        """
        Retrieve chat document ID by shared tag.

        Parameters
        ----------
        chat_id : ChatId
            Chat ID
        tag : str
            Shared tag of the document

        Returns
        -------
        DocId
            Retrieved chat document ID
        """
        ...

    @abstractmethod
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
        ...

    @abstractmethod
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
        ...

    @abstractmethod
    def get_chat_paragraph(
        self, paragraph_id: ParagraphId, chat_id: ChatId
    ) -> SourcedParagraph:
        """
        Retrieves paragraph from the chat.

        Parameters
        ----------
        paragraph_id : ParagraphId
            Paragraph ID
        chat_id : ChatId
            Chat ID

        Returns
        -------
        SourcedParagraph
            Retrieved paragraph
        """
        ...

    @abstractmethod
    def get_chat_unique_paragraphs(
        self, sentence_ids: Iterable[str], chat_id: ChatId
    ) -> Iterable[tuple[int, SourcedParagraph]]:
        """
        Returns unique paragraphs that are associated with the given sentences.

        Parameters
        ----------
        sentence_ids : Iterable[str]
            UUIDs of the sentences
        chat_id : ChatId
            Chat ID

        Returns
        -------
        Iterable[tuple[int, SourcedParagraph]]
            Retrieved paragraphs and their IDs
        """
        ...

    @abstractmethod
    def get_chat_unique_sentences(
        self,
        sentence_ids: Iterable[str],
        chat_id: ChatId,
        before: int = 0,
        after: int = 0,
    ) -> Iterable[tuple[int, SourcedParagraph]]:
        """
        Returns unique sentences wrapped in a paragraph object.

        Surrounding sentences can belong to different paragraphs.

        Parameters
        ----------
        sentence_ids : Iterable[str]
            UUIDs of the sentences
        chat_id : ChatId
            Chat ID
        before : int
            Number of sentences before the selected one to fetch
        after : int
            Number of sentences after the selected one to fetch

        Returns
        -------
        Iterable[tuple[int, SourcedParagraph]]
            Retrieved paragraphs and their IDs
        """
        ...

    @abstractmethod
    def get_chat_unique_sentences_from_paragraph(
        self,
        sentence_ids: Iterable[str],
        chat_id: ChatId,
        before: int = 0,
        after: int = 0,
    ) -> Iterable[tuple[int, SourcedParagraph]]:
        """
        Retrieves unique sentences wrapped in a paragraph object.
        Surrounding sentences have to belong to the same paragraph.

        Parameters
        ----------
        sentence_ids : Iterable[str]
            UUIDs of the sentences
        chat_id : ChatId
            Chat ID
        before : int
            Number of sentences before the selected one to fetch
        after : int
            Number of sentences after the selected one to fetch

        Returns
        -------
        Iterable[tuple[int, SourcedParagraph]]
            Retrieved paragraphs and their IDs
        """
        ...

    @abstractmethod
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
        ...

    @abstractmethod
    def get_chat_history_entries(
        self, chat_id: ChatId
    ) -> Iterable[tuple[int, HistoryEntry]]:
        """
        Retrieves history entries from a given chat.

        Parameters
        ----------
        chat_id : ChatId
            Chat ID

        Returns
        -------
        Iterable[tuple[int, HistoryEntry]]
            History entry IDs along with prompts and responses
        """
        ...

    @abstractmethod
    def get_history_entry_paragraphs(
        self,
        entry_id: int,
        user_id: Optional[UserId] = None,
        chat_id: Optional[ChatId] = None,
    ) -> Iterable[RankedParagraph]:
        """
        Retrieves paragraphs used as sources in a given history entry.

        Parameters
        ----------
        entry_id : int
            History entry ID
        user_id : Optional[UserId]
            When provided, paragraphs referencing documents uploaded
            by multiple users are attributed to this user's own copy
            (if one exists)
        chat_id : Optional[ChatId]
            When provided, copies attached to this chat are preferred
            when attributing paragraphs to documents

        Returns
        -------
        Iterable[RankedParagraph]
            History entry IDs along with prompts and responses
        """
        ...

    @abstractmethod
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
        ...

    @abstractmethod
    def contains_chat(self, chat_id: ChatId) -> bool:
        """
        Checks whether the storage contains a chat.

        Parameters
        ----------
        chat_id : ChatId
            Chat ID

        Returns
        -------
        bool
            True if chat is in the storage
        """
        ...

    @abstractmethod
    def contains_chat_document(self, chat_id: ChatId, doc_id: DocId) -> bool:
        """
        Checks whether the chat contains a document.

        Parameters
        ----------
        chat_id : ChatId
            Chat ID
        doc_id : DocId
            Document ID

        Returns
        -------
        bool
            True if document is in the chat
        """
        ...
