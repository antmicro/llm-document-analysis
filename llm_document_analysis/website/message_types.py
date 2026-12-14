# Copyright (c) 2026 Antmicro <www.antmicro.com>
#
# SPDX-License-Identifier: Apache-2.0


"""
Module containing definitions of backend message types.
"""

from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Self

from pydantic import BaseModel

from llm_document_analysis.chat.history import HistoryEntry
from llm_document_analysis.extract.formats import (
    RankedParagraph,
    build_references,
)
from llm_document_analysis.retrieval.storage.entry import ChatId, DocId, UserId


class SystemMessageType(str, Enum):
    """
    Enum with available values of message types.
    """

    INFO = "info"
    WARNING = "warning"
    ERROR = "error"
    AGENT = "agent"
    COMMAND = "command"
    FILE_ACTION = "file_action"


class FileActionCode(Enum):
    """
    Enum with available values of codes for file
    actions.
    """

    UPLOADED = 1000
    OVERWRITTEN = 1001
    LOADED = 1002
    UNLOADED = 1003
    REFRESHED = 1004
    REMOVED = 1005
    ADDED = 1006
    ALREADY_IN_CONTEXT = 2000
    ALREADY_NOT_IN_CONTEXT = 2001
    NO_SUCH_FILE = 2002
    BAD_TYPE = 3000
    FAILED_CONTEXT = 3001
    FAILED_DATABASE = 3002
    FAILED_PARSE = 3003


class ClientStatusCode(Enum):
    """
    Enum with available values of client statuses.
    """

    PREPARING = 1000
    CONNECTED = 1001
    RELOADING = 1002
    NEW_SESSION_QUEUE = 2000
    CONTEXT_QUEUE = 2001
    LOAD_QUEUE = 2002
    UNLOAD_QUEUE = 2003
    REFRESH_QUEUE = 2004
    REMOVE_QUEUE = 2005
    PROMPT_QUEUE = 2006
    NEW_SESSION = 3000
    CONTEXT = 3001
    LOAD = 3002
    UNLOAD = 3003
    REFRESH = 3004
    REMOVE = 3005
    PROMPT = 3006


@dataclass
class DeviceInfo:
    """
    Object representing one device in system state.

    Attributes
    ----------
    util : str
        Device utilization rate
    ram : str
        Device memory utilization
    used: str
        Used device memory in GB
    total: str
        Total device memory in GB
    """

    util: float
    ram: float
    used: float
    total: float


@dataclass
class Capabilities:
    """
    Capabilities of the currently loaded model.

    Attributes
    ----------
    streaming : bool
        Model support for streaming the response
    vision : bool
        Model support for analyzing images
    """

    streaming: bool
    vision: bool


class ResponseItem(BaseModel):
    """
    The format of the message that will be shown in web UI.
    """

    type: SystemMessageType
    message: str


class SystemItem(BaseModel):
    """
    The format of the system state information that will be shown in web UI.
    """

    type: SystemMessageType
    message: str
    data: List[DeviceInfo]


class TokenItem(BaseModel):
    """
    The format of the message with token information.
    """

    id: str
    token_age: int
    session_age: int


class EncodedTokenItem(TokenItem):
    """
    The format of the message with encoded token information.
    """

    encoded_token: str
    encoded_refresh_token: str


class ChatDescription(BaseModel):
    """
    The format for communicating chat ID.
    """

    id: ChatId


class UserDescription(BaseModel):
    """
    The format for communicating user ID.
    """

    id: UserId


class PromptItem(BaseModel):
    """
    The format of the received message with prompt.
    """

    prompt: str
    chat_id: ChatId


class ChatFeedback(BaseModel):
    """
    The format for receiving user feedback on the current chat.
    """

    id: ChatId
    feedback: bool


class FileDescription(BaseModel):
    """
    The format for referring to concrete files from user.
    """

    name: str
    tag: str


class ResponseChatDocumentInfo(FileDescription):
    """
    The format for referring to concrete files with context information.
    """

    doc_id: DocId
    context: bool


class NewFileDescription(FileDescription):
    """
    The format for referring to newly added files.
    """

    file_type: str
    path: Path


class ResponseDocumentFile(ResponseItem):
    """
    The format of the response that points to the original file
    of a document stored on the server.
    """

    type: SystemMessageType = SystemMessageType.INFO
    message: str = ""
    path: Path
    name: str


class ManageUserDocs(BaseModel):
    """
    The format for managing user documents.
    """

    document_ids: list[DocId]


class ManageChatDocs(BaseModel):
    """
    The format for managing chat documents.
    """

    document_ids: list[DocId]
    chat_id: ChatId


class ManageChatTag(BaseModel):
    """
    The format for managing chat documents based on their tags.
    """

    tag: str
    chat_id: ChatId


class Paragraph(BaseModel):
    """Paragraph representation for client-server communication."""

    source: str
    filename: str
    headings: List[str]
    sentences: List[str]
    query_score: float
    response_score: float


class FileAction(FileDescription):
    """
    The format for referring to a processed file with a code after
    upload.
    """

    doc_id: DocId | None
    code: FileActionCode

    @classmethod
    def from_file_description(
        cls,
        file_description: FileDescription,
        doc_id: DocId | None,
        code: FileActionCode,
    ) -> Self:
        return cls(
            doc_id=doc_id,
            name=file_description.name,
            tag=file_description.tag,
            code=code,
        )


class ResponseFileActions(ResponseItem):
    """
    The format of the response that returns the information about managed
    files.
    """

    type: SystemMessageType = SystemMessageType.FILE_ACTION
    message: str = ""
    file_actions: list[FileAction]


class ResponseOptions(ResponseItem):
    """
    The format of the response that returns the information about some
    collection of available options.
    """

    options: List[str]
    default: Optional[str] = None


class ResponseTypeOptions(ResponseOptions):
    """
    The format of the response that returns source types as well as the their
    mapping from file extensions.
    """

    file_extension_mapping: Dict[str, List[str]]


class ResponseHistoryEntry(ResponseItem):
    """
    The format of the response that returns history entry information.
    """

    response: str
    prompt: Optional[str]
    context: Optional[List[str]]
    references: Optional[Dict[int, Dict[str, Any]]] = None

    @classmethod
    def from_history_entry(
        cls,
        message: str,
        history_entry: HistoryEntry,
        get_components: Optional[Callable[[int], List[str]]] = None,
    ) -> "ResponseHistoryEntry":
        type = (
            SystemMessageType.COMMAND
            if history_entry.prompt is None
            else SystemMessageType.AGENT
        )
        ranked_paragraphs = [
            p
            for p in (history_entry.paragraphs or [])
            if isinstance(p, RankedParagraph)
        ]
        references = (
            build_references(ranked_paragraphs, get_components)
            if get_components is not None and ranked_paragraphs
            else None
        )
        return cls(
            type=type,
            message=message,
            response=str(history_entry.response),
            prompt=history_entry.prompt,
            context=history_entry.context,
            references=references,
        )


class SimpleHistoryEntry(BaseModel):
    """
    The format for storing prompts and responses.
    """

    prompt: Optional[str]
    response: Optional[str]


class Component(BaseModel):
    """
    The format for describing a component.
    """

    name: str
    url: str


class ComponentOptions(ResponseItem):
    """
    The format of the response that returns a list of available components.
    """

    components: list[Component]


class ChatContent(BaseModel):
    """
    The format for retrieving detailed chat information.
    """

    history: list[ResponseHistoryEntry]
    documents: list[ResponseChatDocumentInfo]
    components: list[str]
    model: Optional[str] = None


class ChatData(BaseModel):
    """
    The format for retrieving basic chat data.
    """

    id: str
    name: str
    timestamp: str


class ChatList(BaseModel):
    """
    The format for retrieving a list of chats.
    """

    data: list[ChatData]
