# Copyright (c) 2026 Antmicro <www.antmicro.com>
#
# SPDX-License-Identifier: Apache-2.0


"""
Module for creating database entries.
"""

from dataclasses import dataclass
from typing import Optional

UserId = str
ChatId = str
DocId = int
ParagraphId = int


@dataclass
class DocumentInsertQuery:
    """
    Base class of a query used to insert document into the storage.

    Attributes
    ----------
    path : str
        Path to the file
    owner_id : UserId
        Owner of the document
    source_type : str
        Source type of the document
    tag : str
        Tag of the document
    name : str
        Name of the document
    """

    path: str
    owner_id: UserId
    source_type: str
    tag: str
    name: str


@dataclass
class DocumentInsertQueryWithHash(DocumentInsertQuery):
    """
    Query used to insert document into the storage.

    hash : str
        Hash of the document
    """

    hash: str = ""


@dataclass
class DocumentEntry(DocumentInsertQueryWithHash):
    """
    Storage entry representing a user document.

    Attributes
    ----------
    id : DocId
        Document ID
    """

    id: DocId = 0


@dataclass
class ChatDocumentInsertQuery:
    """
    Query used to add document to the chat.

    Attributes
    ----------
    doc_id : DocId
        Document ID
    chat_id : ChatId
        Chat to which the document is added
    added_by : UserId
        User ID which added the document
    context : bool
        Whether document is in the context
    id : int
        Entry ID
    """

    doc_id: DocId
    chat_id: ChatId
    added_by: UserId
    context: bool


@dataclass
class ChatDocumentEntry(ChatDocumentInsertQuery):
    """
    Storage entry representing a chat document.

    Attributes
    ----------
    id : int
        Entry ID
    """

    id: int


@dataclass
class ChatDocumentInformation:
    """
    Combines `DocumentEntry` and `ChatDocumentEntry`.

    Attributes
    ----------
    document : DocumentEntry
        General document information
    chat : ChatDocumentEntry
        Information about document in chat
    """

    document: DocumentEntry
    chat: ChatDocumentEntry


@dataclass
class ChatEntry:
    """
    Database entry representing a chat.

    Attributes
    ----------
    uuid : str
        Chat ID
    creator_id : UserId
        User ID who created the chat
    timestamp : Optional[str]
        Time when chat was created
    name : Optional[str]
        First prompt in the chat
    model : Optional[str]
        Model selected for the chat
    """

    uuid: str
    creator_id: UserId
    timestamp: Optional[str] = None
    name: Optional[str] = None
    model: Optional[str] = None
