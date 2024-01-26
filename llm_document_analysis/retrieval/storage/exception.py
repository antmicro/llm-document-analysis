# Copyright (c) 2026 Antmicro <www.antmicro.com>
#
# SPDX-License-Identifier: Apache-2.0


"""
Module for database exceptions.
"""

from typing import Generic, TypeVar

from llm_document_analysis.retrieval.storage.entry import ChatId, DocId, UserId

T = TypeVar("T")


class _WithId(Exception, Generic[T]):
    def __init__(self, *args, id: T | None = None, **kwargs):
        super().__init__(*args, **kwargs)
        self.id = id


class _DocumentException(_WithId[DocId]):
    def __init__(
        self,
        *args,
        path: str | None = None,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self.path = path


class _ChatException(_WithId[ChatId]):

    ...


class _UserException(_WithId[UserId]):

    ...


class DocumentNotFoundError(_DocumentException):
    """Document can not be found in the database."""

    ...


class DocumentAlreadyExistsError(_DocumentException):
    """Document already exists in the database."""

    ...


class DocumentAlreadyInContextError(_DocumentException):
    """Document is already in context."""

    ...


class DocumentAlreadyNotInContextError(_DocumentException):
    """Document is not in context."""

    ...


class ChatNotFoundError(_ChatException):
    """Chat is not be found in the database."""

    ...


class ChatAlreadyExistsError(_ChatException):
    """Chat already exists in the database."""

    ...


class ChatDocumentNotFoundError(_ChatException):
    """Document is not attached to the chat."""

    ...


class ChatDocumentAlreadyExistsError(_ChatException):
    """Document is already attached to the chat."""

    ...


class UserNotFoundError(_UserException):
    """User cannot be found in the database."""

    ...


class UserAlreadyExistsError(_UserException):
    """User already exists in the database."""

    ...


class HashNotFoundError(Exception):
    """Document hash is not found in the database."""

    ...


class HashAlreadyExistsError(Exception):
    """Document hash is already in the storage."""

    ...


class InternalStateError(Exception):
    """Inconsistency in the storage which is not supposed to happen."""

    ...
