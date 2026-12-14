# Copyright (c) 2026 Antmicro <www.antmicro.com>
#
# SPDX-License-Identifier: Apache-2.0


"""
Module containing SQLite based document storage.
"""

import json
import sqlite3
import uuid
from datetime import datetime
from typing import (
    Any,
    Iterable,
    Optional,
)

from llm_document_analysis.chat.history import HistoryEntry
from llm_document_analysis.extract.formats import (
    BBox,
    Document,
    Paragraph,
    RankedParagraph,
    SourcedParagraph,
)
from llm_document_analysis.retrieval.storage.base import (
    ChatId,
    DocId,
    Storage,
    UserId,
)
from llm_document_analysis.retrieval.storage.entry import (
    ChatDocumentEntry,
    ChatDocumentInformation,
    ChatDocumentInsertQuery,
    ChatEntry,
    DocumentEntry,
    DocumentInsertQueryWithHash,
    ParagraphId,
)
from llm_document_analysis.retrieval.storage.exception import (
    ChatAlreadyExistsError,
    ChatDocumentAlreadyExistsError,
    ChatDocumentNotFoundError,
    ChatNotFoundError,
    DocumentAlreadyExistsError,
    DocumentAlreadyInContextError,
    DocumentAlreadyNotInContextError,
    DocumentNotFoundError,
    HashAlreadyExistsError,
    HashNotFoundError,
    InternalStateError,
    UserAlreadyExistsError,
    UserNotFoundError,
)

##########
# Checks #
##########


def check_document(should_exist=True):
    """
    Decorator checking if document exists in the storage.
    """

    def wrapper(method):
        def check(self, *args, **kwargs):
            if "query" in kwargs:
                exists = (
                    self._fetchone(
                        """SELECT id FROM documents
                            WHERE owner_id = ? AND tag = ? AND path = ?;""",
                        kwargs["query"].owner_id,
                        kwargs["query"].tag,
                        kwargs["query"].path,
                    )
                    is not None
                )
                doc = kwargs["query"].path
            if "doc_id" in kwargs:
                doc = kwargs["doc_id"]
                exists = self.contains_document(doc)
            if should_exist and not exists:
                raise DocumentNotFoundError(doc)
            if not should_exist and exists:
                raise DocumentAlreadyExistsError(doc)
            return method(self, *args, **kwargs)

        return check

    return wrapper


def check_paragraph(should_exist=True):
    """
    Decorator checking if paragraph exists in the storage.
    """

    def wrapper(method):
        def check(self, *args, **kwargs):
            if "paragraph_id" in kwargs:
                if should_exist and not self._contains_document_paragraph(
                    kwargs["paragraph_id"]
                ):
                    raise InternalStateError(
                        f"Paragraph {kwargs['paragraph_id']} does not exist"
                    )
                if not should_exist and self._contains_document_paragraph(
                    kwargs["paragraph_id"]
                ):
                    raise InternalStateError(
                        f"Paragraph {kwargs['paragraph_id']} already exists"
                    )
            return method(self, *args, **kwargs)

        return check

    return wrapper


def check_user(should_exist=True):
    """
    Decorator checking if user exists in the storage.
    """

    def wrapper(method):
        def check(self, *args, **kwargs):
            if "user_id" in kwargs:
                user = kwargs["user_id"]
            if "query" in kwargs:
                user = kwargs["query"].owner_id
            if "chat_query" in kwargs:
                user = kwargs["chat_query"].added_by
            if should_exist and not self.contains_user(user):
                raise UserNotFoundError(id=user)
            if not should_exist and self.contains_user(user):
                raise UserAlreadyExistsError(id=user)
            return method(self, *args, **kwargs)

        return check

    return wrapper


def check_chat(should_exist=True):
    """
    Decorator checking if chat exists in the storage.
    """

    def wrapper(method):
        def check(self, *args, **kwargs):
            if "chat_id" in kwargs:
                chat = kwargs["chat_id"]
            if "chat_query" in kwargs:
                chat = kwargs["chat_query"].chat_id
            if should_exist and not self.contains_chat(chat):
                raise ChatNotFoundError(chat)
            if not should_exist and self.contains_chat(chat):
                raise ChatAlreadyExistsError(chat)
            return method(self, *args, **kwargs)

        return check

    return wrapper


def check_chat_document(should_exist=True):
    """
    Decorator checking if chat document exists in the storage.
    """

    def wrapper(method):
        def check(self, *args, **kwargs):
            if "chat_id" in kwargs:
                chat = kwargs["chat_id"]
            if "doc_id" in kwargs:
                doc = kwargs["doc_id"]
            if "chat_query" in kwargs:
                chat = kwargs["chat_query"].chat_id
                doc = kwargs["chat_query"].doc_id
            if should_exist and not self.contains_chat_document(chat, doc):
                raise ChatDocumentNotFoundError(chat)
            if not should_exist and self.contains_chat_document(chat, doc):
                raise ChatDocumentAlreadyExistsError(chat)
            return method(self, *args, **kwargs)

        return check

    return wrapper


def check_hash(should_exist=True):
    """
    Decorator checking if document hash exists in the storage.
    """

    def wrapper(method):
        def check(self, *args, **kwargs):
            if "hash" in kwargs:
                if should_exist and not self.contains_document_hash(
                    kwargs["hash"]
                ):
                    raise HashNotFoundError(kwargs["hash"])
                if not should_exist and self.contains_document_hash(
                    kwargs["hash"]
                ):
                    raise HashAlreadyExistsError(kwargs["hash"])
            return method(self, *args, **kwargs)

        return check

    return wrapper


class SqliteStorage(Storage):
    """
    SQLite based document storage.
    """

    def __init__(self, location: str) -> None:
        """
        Creates SqliteStorage instance.

        Parameters
        ----------
        location : str
            Location of the database
        """
        super().__init__(location)
        self.conn = sqlite3.connect(location)
        self._create_tables()

    #############
    # Documents #
    #############

    @check_document(should_exist=False)
    @check_user(should_exist=True)
    def add_document(self, query: DocumentInsertQueryWithHash) -> DocId:
        with self.conn:
            return self.conn.execute(
                """INSERT INTO documents(owner_id, path, type, tag, name, hash, timestamp) VALUES(?, ?, ?, ?, ?, ?, ?);""",  # noqa: E501
                (
                    query.owner_id,
                    query.path,
                    query.source_type,
                    query.tag,
                    query.name,
                    query.hash,
                    datetime.now(),
                ),
            ).lastrowid

    def get_document_id(
        self, query: DocumentInsertQueryWithHash
    ) -> DocId | None:
        with self.conn:
            rowid = self.conn.execute(
                """SELECT id FROM documents WHERE hash == ? AND name == ?""",  # noqa: E501
                (
                    query.hash,
                    query.name,
                ),
            ).fetchone()
            if rowid:
                return rowid[0]
            return None

    def get_document_id_by_name(self, name: str) -> DocId | None:
        with self.conn:
            return self._fetchone(
                """SELECT id FROM documents WHERE name = ?""",
                name,
            )

    @check_document(should_exist=True)
    def remove_document(self, doc_id: DocId):
        with self.conn:
            self.conn.execute("DELETE FROM documents WHERE id = ?;", (doc_id,))

    @check_document(should_exist=True)
    @check_user(should_exist=True)
    def share_document(self, doc_id: DocId, user_id: UserId):
        with self.conn:
            self.conn.execute(
                "INSERT INTO sharedDocuments(user_id, doc_id) VALUES (?, ?);",
                (
                    user_id,
                    doc_id,
                ),
            ).lastrowid

    @check_document(should_exist=True)
    def add_component(self, name: str, doc_id: DocId, url: str):
        with self.conn:
            return self.conn.execute(
                """INSERT INTO components(name, doc_id, url)
                    VALUES (?, ?, ?);""",
                (name, doc_id, url),
            ).lastrowid

    @check_hash(should_exist=True)
    def add_document_paragraphs(
        self, hash: str, paragraphs: Iterable[Paragraph]
    ) -> list[ParagraphId]:
        with self.conn:
            ids = []
            for par in paragraphs:
                uuids = [str(uuid.uuid4()) for _ in par.sentences]
                latest = self._get_sentence_number()
                nums = [latest + i for i, _ in enumerate(par.sentences)]
                bbox_json = (
                    json.dumps(par.bbox.model_dump()) if par.bbox else None
                )
                par_id = self.conn.execute(
                    """INSERT INTO paragraphs(doc_hash, page, bbox)
                        VALUES (?, ?, ?);""",
                    (hash, par.page, bbox_json),
                ).lastrowid

                self.conn.executemany(
                    """INSERT INTO sentences(uuid, paragraph_id, content, num)
                        VALUES (?, ?, ?, ?);""",
                    [
                        (uuid, par_id, c, num)
                        for uuid, c, num in zip(uuids, par.sentences, nums)
                    ],
                )
                self.conn.executemany(
                    "INSERT INTO headings(paragraph_id, content)VALUES (?, ?);",  # noqa: E501
                    [(par_id, c) for c in par.headings],
                )
                ids.append(par_id)
            return ids

    def remove_document_paragraphs(self, hash: str):
        with self.conn:
            par_ids = self._fetchall(
                "SELECT paragraphs.id FROM paragraphs WHERE doc_hash = ?;",
                hash,
            )

            marks = ", ".join(["?" for _ in range(len(par_ids))])
            self.conn.execute(
                f"DELETE FROM sentences WHERE paragraph_id IN ({marks});",
                par_ids,
            )

            self.conn.execute(
                f"DELETE FROM headings WHERE paragraph_id IN ({marks})",
                par_ids,
            )

            self.conn.execute(
                "DELETE FROM paragraphs WHERE doc_hash = ?;", (hash,)
            )

    @check_document(should_exist=True)
    def update_document_hash(self, hash: str, doc_id: DocId):
        with self.conn:
            self.conn.execute(
                "UPDATE documents SET hash = ?, timestamp = ? WHERE id = ?;",
                (
                    hash,
                    datetime.now(),
                    doc_id,
                ),
            )

    def get_document_entry(self, doc_id: DocId) -> DocumentEntry:
        res = self._fetchone(
            """SELECT owner_id, path, type, tag, name, hash
                FROM documents WHERE id = ?;""",
            doc_id,
        )
        if res is None:
            raise DocumentNotFoundError(id=doc_id)

        owner_id, path, type, tag, name, hash = res
        return DocumentEntry(
            id=doc_id,
            owner_id=owner_id,
            path=path,
            source_type=type,
            tag=tag,
            name=name,
            hash=hash,
        )

    def get_component_datasheet(self, component: str) -> DocId:
        return self._fetchone(
            """SELECT doc_id FROM components WHERE name = ?;""",
            component,
        )

    def get_components(self) -> Iterable[tuple[str, str]]:
        return self._fetchall("SELECT name, url FROM components")

    @check_document(should_exist=True)
    def get_document_components(self, doc_id: DocId) -> Iterable[str]:
        return self._fetchall(
            """SELECT name FROM components WHERE doc_id = ?;""",
            doc_id,
        )

    def get_document_components_by_hash(self, hash: str) -> Iterable[str]:
        return self._fetchall(
            """SELECT components.name FROM components
                JOIN documents ON components.doc_id = documents.id
                WHERE hash = ?;""",
            hash,
        )

    def get_document_type_by_hash(self, hash: str) -> str:
        res = self._fetchone(
            "SELECT type FROM documents WHERE hash = ?;", hash
        )
        if res is None:
            raise HashNotFoundError(hash)

        return res

    def get_document_sentence_uuids_by_hash(self, hash: str) -> Iterable[str]:
        return self._fetchall(
            """SELECT uuid FROM paragraphs
                JOIN sentences ON paragraphs.id = sentences.paragraph_id
                WHERE doc_hash = ?;""",
            hash,
        )

    def get_paragraph_sentence_uuids(
        self, par_id: ParagraphId
    ) -> Iterable[str]:
        return self._fetchall(
            """SELECT uuid FROM paragraphs
                JOIN sentences ON paragraphs.id = sentences.paragraph_id
                WHERE paragraphs.id = ?;""",
            par_id,
        )

    def get_document_content(self, hash: str) -> Iterable[str]:
        return self._fetchall(
            """SELECT content FROM paragraphs
                JOIN sentences ON paragraphs.id = sentences.paragraph_id
                WHERE doc_hash = ?;""",
            hash,
        )

    def get_document_paragraphs_by_hash(
        self, hash: str
    ) -> list[SourcedParagraph]:
        rows = self._fetchall(
            """SELECT s.content, p.page, p.bbox, p.id
                FROM paragraphs p
                JOIN sentences s ON s.paragraph_id = p.id
                WHERE p.doc_hash = ?
                ORDER BY p.id;""",
            hash,
        )
        return [
            SourcedParagraph(
                headings=[],
                sentences=[content],
                source="",
                filename="",
                doc_id=0,
                par_id=par_id,
                page=page,
                bbox=BBox(**json.loads(bbox_json)) if bbox_json else None,
            )
            for content, page, bbox_json, par_id in rows
        ]

    def get_paragraph_document(self, par_id: ParagraphId) -> str:
        return self._fetchone(
            "SELECT doc_hash FROM paragraphs WHERE id = ?;", par_id
        )

    def contains_document_hash(self, hash: str) -> bool:
        res = self._fetchone("SELECT id FROM documents WHERE hash = ?;", hash)
        return res is not None

    def contains_shared_document(self, doc_id: DocId, user_id: UserId) -> bool:
        res = self._fetchone(
            """SELECT id FROM sharedDocuments
                WHERE doc_id = ? AND user_id = ?;""",
            doc_id,
            user_id,
        )
        return res is not None

    def contains_document(self, doc_id: DocId) -> bool:
        query = "SELECT id FROM documents WHERE id = ?;"
        return self._fetchone(query, doc_id) is not None

    #########
    # Users #
    #########

    @check_user(should_exist=False)
    def add_user(self, user_id: UserId):
        with self.conn:
            self.conn.execute("INSERT INTO users(id) VALUES(?);", (user_id,))

    @check_user(should_exist=True)
    def remove_user(self, user_id: UserId):
        with self.conn:
            self.conn.execute("DELETE FROM users WHERE id = ?;", (user_id,))

    @check_user(should_exist=True)
    def get_user_document_entries(
        self, user_id: UserId
    ) -> Iterable[DocumentEntry]:
        res = self._fetchall(
            """SELECT id, path, type, tag, name, hash
                FROM documents WHERE owner_id = ?;""",
            user_id,
        )
        return [
            DocumentEntry(
                id=id,
                owner_id=user_id,
                path=path,
                source_type=type,
                tag=tag,
                name=name,
                hash=hash,
            )
            for id, path, type, tag, name, hash in res
        ]

    @check_user(should_exist=True)
    def get_user_tags(self, user_id: UserId) -> Iterable[str]:
        return set(
            self._fetchall(
                "SELECT tag FROM documents WHERE owner_id = ?;",
                user_id,
            )
        )

    def get_user_chats(self, user_id: UserId) -> Iterable[ChatEntry]:
        rows = self._fetchall(
            """
            SELECT chats.uuid, chats.timestamp, historyEntries.prompt
            FROM chats
            JOIN historyEntries ON historyEntries.chat_id = chats.uuid
            WHERE chats.creator_id = ?
            ORDER BY historyEntries.timestamp;
            """,
            user_id,
        )
        timestamps = {}
        prompts = {}
        for chat_id, timestamp, prompt in rows:
            if chat_id not in timestamps:
                timestamps[chat_id] = timestamp
                prompts[chat_id] = prompt
        timestamps = {
            k: v
            for k, v in sorted(
                timestamps.items(), key=lambda item: item[1], reverse=True
            )
        }
        return [
            ChatEntry(
                uuid=chat_id,
                creator_id=user_id,
                timestamp=timestamp,
                name=prompts[chat_id],
            )
            for chat_id, timestamp in timestamps.items()
        ]

    def contains_user(self, user_id) -> bool:
        query = "SELECT id FROM users WHERE id = ?;"
        return bool(self._fetchone(query, user_id))

    #########
    # Chats #
    #########

    @check_user(should_exist=True)
    @check_chat(should_exist=False)
    def add_chat(self, chat_id: ChatId, user_id: UserId):
        with self.conn:
            self.conn.execute(
                """
                INSERT INTO chats(uuid, creator_id, timestamp)
                VALUES(?, ?, ?);
                """,
                (chat_id, user_id, datetime.now()),
            )

    @check_chat(should_exist=True)
    def remove_chat(self, chat_id: ChatId):
        with self.conn:
            self.conn.execute("DELETE FROM chats WHERE uuid = ?;", (chat_id,))

    @check_chat(should_exist=True)
    def set_chat_model(self, chat_id: ChatId, model: str):
        with self.conn:
            self.conn.execute(
                "UPDATE chats SET model = ? WHERE uuid = ?;",
                (model, chat_id),
            )

    @check_user(should_exist=True)
    @check_chat(should_exist=True)
    def join_chat(self, chat_id: ChatId, user_id: UserId):
        with self.conn:
            self.conn.execute(
                """INSERT INTO participations(user_id, chat_id)
                    VALUES(?, ?);""",
                (user_id, chat_id),
            ).lastrowid

    @check_chat(should_exist=True)
    def save_chat(self, chat_id: ChatId, feedback: Optional[bool]):
        with self.conn:
            self.conn.execute(
                """INSERT INTO savedChats(chat_id, feedback)
                    VALUES(?, ?);""",
                (chat_id, feedback),
            ).lastrowid

    def get_saved_chats(self) -> list[dict]:
        chats = [
            {
                "id": chat_id,
                "feedback": feedback,
            }
            for chat_id, feedback in self._fetchall(
                """SELECT chat_id, feedback FROM savedChats
                    JOIN chats ON savedChats.chat_id = chats.uuid"""
            )
        ]

        for chat in chats:
            chat["history"] = [
                {
                    "prompt": prompt,
                    "response": response,
                }
                for prompt, response in self._fetchall(
                    """SELECT prompt, response
                        FROM historyEntries WHERE chat_id = ?;""",
                    chat["id"],
                )
            ]

            chat["documents"] = [
                path
                for path in self._fetchall(
                    """SELECT path FROM documents JOIN chatDocuments
                        ON documents.id == chatDocuments.doc_id
                        WHERE chat_id = ?;""",
                    chat["id"],
                )
            ]

        return chats

    @check_chat_document(should_exist=False)
    @check_user(should_exist=True)
    @check_chat(should_exist=True)
    def add_chat_document(self, chat_query: ChatDocumentInsertQuery):
        with self.conn:
            self.conn.execute(
                """INSERT INTO chatDocuments(
                    doc_id,
                    chat_id,
                    added_by,
                    context
                ) VALUES(?, ?, ?, ?);""",
                (
                    chat_query.doc_id,
                    chat_query.chat_id,
                    chat_query.added_by,
                    chat_query.context,
                ),
            )

    @check_document(should_exist=True)
    @check_chat(should_exist=True)
    def remove_chat_document(self, chat_id: ChatId, doc_id: DocId):
        with self.conn:
            self.conn.execute(
                "DELETE FROM chatDocuments WHERE chat_id = ? AND doc_id = ?;",
                (chat_id, doc_id),
            )

    @check_chat_document(should_exist=True)
    @check_document(should_exist=True)
    @check_chat(should_exist=True)
    def add_chat_context_document(self, chat_id: ChatId, doc_id: DocId):
        context = self.get_chat_document_entry(
            chat_id=chat_id, doc_id=doc_id
        ).context
        if context:
            raise DocumentAlreadyInContextError(id=doc_id)

        with self.conn:
            self.conn.execute(
                """UPDATE chatDocuments SET context = 1
                    WHERE chat_id = ? AND doc_id = ?""",
                (chat_id, doc_id),
            )

    @check_chat_document(should_exist=True)
    @check_document(should_exist=True)
    @check_chat(should_exist=True)
    def remove_chat_context_document(self, chat_id: ChatId, doc_id: DocId):
        context = self.get_chat_document_entry(
            chat_id=chat_id, doc_id=doc_id
        ).context
        if not context:
            raise DocumentAlreadyNotInContextError(doc_id)

        with self.conn:
            self.conn.execute(
                """UPDATE chatDocuments SET context = 0
                    WHERE chat_id = ? AND doc_id = ?;""",
                (chat_id, doc_id),
            )

    @check_user(should_exist=True)
    @check_chat(should_exist=True)
    def add_history_entry(
        self,
        chat_id: ChatId,
        user_id: UserId,
        response: str,
        prompt: str,
        summary: str,
    ) -> int:
        with self.conn:
            return self.conn.execute(
                """INSERT INTO historyEntries(
                    chat_id,
                    user_id,
                    timestamp,
                    response,
                    prompt,
                    summary
                ) VALUES(?, ?, ?, ?, ?, ?);""",
                (chat_id, user_id, datetime.now(), response, prompt, summary),
            ).lastrowid

    def update_history_entry(self, entry_id: int, response: str):
        with self.conn:
            self.conn.execute(
                """UPDATE historyEntries SET response = ?
                    WHERE id = ?;""",
                (response, entry_id),
            )

    def add_paragraph_entry(
        self,
        history_entry_id: int,
        paragraph_id: int,
        query_score: float,
        response_score: float,
    ):
        with self.conn:
            self.conn.execute(
                """INSERT INTO paragraphEntries(
                    history_entry_id,
                    paragraph_id,
                    query_score,
                    response_score
                ) VALUES(?, ?, ?, ?);""",
                (
                    history_entry_id,
                    paragraph_id,
                    float(query_score),
                    float(response_score),
                ),
            )

    def get_chat_document(self, chat_id: ChatId, doc_id: DocId) -> Document:
        par_ids = self._fetchall(
            """SELECT paragraphs.id FROM chatDocuments
                JOIN documents ON chatDocuments.doc_id = documents.id
                JOIN paragraphs ON paragraphs.doc_hash=documents.hash
                WHERE documents.id=?;""",
            doc_id,
        )

        paragraphs = [
            self.get_chat_paragraph(paragraph_id=par_id, chat_id=chat_id)
            for par_id in par_ids
        ]

        path, source_type = self._fetchone(
            """SELECT path, type FROM documents
                WHERE documents.id=?;""",
            doc_id,
        )

        return Document(
            path=path,
            source_type=source_type,
            entries=paragraphs,
        )

    def get_chat_entry(self, chat_id: ChatId) -> ChatEntry:
        res = self._fetchone(
            "SELECT creator_id, model FROM chats WHERE uuid = ?", chat_id
        )
        if res is None:
            raise ChatNotFoundError(id=chat_id)

        creator_id, model = res
        return ChatEntry(uuid=chat_id, creator_id=creator_id, model=model)

    def get_chat_context(self, chat_id: ChatId) -> Iterable[str]:
        return self._fetchall(
            """SELECT uuid FROM chatContext
                WHERE chat_id=? AND context=1;""",
            chat_id,
        )

    def get_chat_context_document_ids(
        self, chat_id: ChatId
    ) -> Iterable[DocId]:
        return self._fetchall(
            """SELECT doc_id FROM chatDocuments
                WHERE chat_id=? AND context=1;""",
            chat_id,
        )

    @check_document(should_exist=True)
    @check_chat(should_exist=True)
    def get_chat_document_entry(
        self,
        chat_id: ChatId,
        doc_id: DocId,
    ) -> ChatDocumentEntry:
        res = self._fetchone(
            """SELECT id, added_by, context FROM chatDocuments
                WHERE chat_id = ? AND doc_id = ?;""",
            chat_id,
            doc_id,
        )
        assert res is not None
        id, added_by, context = res
        chat_doc_entry = ChatDocumentEntry(
            id=id,
            doc_id=doc_id,
            chat_id=chat_id,
            added_by=added_by,
            context=context,
        )
        return chat_doc_entry

    @check_chat(should_exist=True)
    def get_chat_documents_information(
        self, chat_id: ChatId
    ) -> Iterable[ChatDocumentInformation]:
        chat_doc_entries = [
            ChatDocumentEntry(
                id=id,
                doc_id=doc_id,
                chat_id=chat_id,
                added_by=added_by,
                context=context,
            )
            for id, doc_id, added_by, context in self._fetchall(
                """SELECT id, doc_id, added_by, context
                    FROM chatDocuments WHERE chat_id = ?;""",
                chat_id,
            )
        ]
        doc_entries = [
            self.get_document_entry(doc_entry.doc_id)
            for doc_entry in chat_doc_entries
        ]
        return (
            ChatDocumentInformation(document=doc_entry, chat=chat_doc_entry)
            for doc_entry, chat_doc_entry in zip(doc_entries, chat_doc_entries)
        )

    @check_chat(should_exist=True)
    def get_chat_document_by_tag(self, chat_id: ChatId, tag: str) -> DocId:
        return self._fetchone(
            """SELECT doc_id FROM chatContext
                JOIN documents on doc_id = documents.id
                WHERE chat_id = ? AND tag = ?;""",
            chat_id,
            tag,
        )

    @check_chat(should_exist=True)
    def get_chat_document_by_sentence(
        self, sentence_id: str, chat_id: ChatId
    ) -> Document:
        doc_id = self._fetchone(
            """SELECT doc_id FROM chatContext
                WHERE chat_id = ? AND uuid = ?;""",
            chat_id,
            sentence_id,
        )

        if not doc_id:
            raise DocumentNotFoundError(
                "Sentence did not match any document in chat"
            )

        return self.get_chat_document(chat_id, doc_id)

    @check_chat(should_exist=True)
    def get_chat_sentence_uuids(
        self, chat_id: ChatId, context: bool
    ) -> Iterable[str]:
        context_condition = " AND context = 1" if context else ""
        return self._fetchall(
            f"""SELECT uuid FROM chatContext
                WHERE chat_id = ?{context_condition};""",
            chat_id,
        )

    @check_chat(should_exist=True)
    def get_chat_paragraph(
        self, paragraph_id: ParagraphId, chat_id: ChatId
    ) -> SourcedParagraph:
        paragraph = self._get_document_paragraph(paragraph_id=paragraph_id)
        with self.conn:
            source, name, doc_id = self._fetchone(
                """SELECT chatContext.path, documents.name, documents.id
                    FROM chatContext
                    JOIN documents ON documents.id = chatContext.doc_id
                    WHERE chat_id = ? AND paragraph_id = ?
                    ORDER BY documents.id""",
                chat_id,
                paragraph_id,
            )
        return paragraph.add_source(source, name, doc_id)

    @check_chat(should_exist=True)
    def get_chat_unique_paragraphs(
        self, sentence_ids: Iterable[str], chat_id: ChatId
    ) -> Iterable[tuple[int, SourcedParagraph]]:
        with self.conn:
            res = [
                self._fetchone(
                    """SELECT paragraph_id FROM chatContext
                        WHERE uuid = ?;""",
                    sentence_id,
                )
                for sentence_id in sentence_ids
            ]

        return [
            (
                par_id,
                self.get_chat_paragraph(paragraph_id=par_id, chat_id=chat_id),
            )
            for par_id in set(res)
        ]

    @check_chat(should_exist=True)
    def get_chat_unique_sentences(
        self,
        sentence_ids: Iterable[str],
        chat_id: ChatId,
        before: int = 0,
        after: int = 0,
    ) -> Iterable[tuple[int, SourcedParagraph]]:
        paragraphs = []
        count = self._get_sentence_number()
        for sentence_id in sentence_ids:
            sentence, sentence_num, document = self._fetchone(
                """SELECT content, num, doc_hash FROM sentences
                    JOIN paragraphs ON paragraphs.id=sentences.paragraph_id
                    WHERE uuid=?""",
                sentence_id,
            )
            paragraph_id = self._fetchone(
                "SELECT paragraph_id FROM sentences WHERE uuid=?", sentence_id
            )
            if sentence is None or paragraph_id is None:
                continue
            if sentence in [s for p in paragraphs for s in p.sentences]:
                continue
            paragraph = self.get_chat_paragraph(
                paragraph_id=paragraph_id, chat_id=chat_id
            )

            content = []
            for i in range(1, before + 1):
                if sentence_num - i < 0:
                    break
                sentence_content, sentence_doc = self._fetchone(
                    """SELECT content, doc_hash FROM sentences
                        JOIN paragraphs ON paragraphs.id=sentences.paragraph_id
                        WHERE num=?""",
                    sentence_num - i,
                )
                if document != sentence_doc:
                    break
                content.append(sentence_content)
            content.append(sentence)
            for i in range(1, after + 1):
                if sentence_num + i >= count:
                    break
                sentence_content, sentence_doc = self._fetchone(
                    """SELECT content, doc_hash FROM sentences
                        JOIN paragraphs ON paragraphs.id=sentences.paragraph_id
                        WHERE num=?""",
                    sentence_num + i,
                )
                if document != sentence_doc:
                    break
                content.append(sentence_content)

            paragraph.sentences = content
            paragraphs.append((paragraph_id, paragraph))

        return paragraphs

    def get_chat_unique_sentences_from_paragraph(
        self,
        sentence_ids: Iterable[str],
        chat_id: ChatId,
        before: int = 0,
        after: int = 0,
    ) -> Iterable[tuple[int, SourcedParagraph]]:
        paragraphs = []
        for sentence_id in sentence_ids:
            sentence = self._fetchone(
                "SELECT content FROM sentences WHERE uuid=?", sentence_id
            )
            paragraph_id = self._fetchone(
                "SELECT paragraph_id FROM sentences WHERE uuid=?", sentence_id
            )
            if sentence is None or paragraph_id is None:
                continue
            if sentence in [s for p in paragraphs for s in p.sentences]:
                continue
            paragraph = self.get_chat_paragraph(
                paragraph_id=paragraph_id, chat_id=chat_id
            )

            content = []
            sentence_index = paragraph.sentences.index(sentence)
            for i in range(1, before + 1):
                if sentence_index - i < 0:
                    break
                content.append(paragraph.sentences[sentence_index - i])
            content.append(sentence)
            for i in range(1, after + 1):
                if sentence_index + i >= len(paragraph.sentences):
                    break
                content.append(paragraph.sentences[sentence_index + i])

            paragraph.sentences = content
            paragraphs.append((paragraph_id, paragraph))

        return paragraphs

    @check_chat(should_exist=True)
    def get_chat_tags(self, chat_id: ChatId) -> Iterable[str]:
        return set(
            self._fetchall(
                """SELECT tag FROM documents JOIN chatDocuments
                ON documents.id = chatDocuments.doc_id
                WHERE chat_id = ?;""",
                chat_id,
            )
        )

    @check_chat(should_exist=True)
    def get_chat_history_entries(
        self, chat_id: ChatId
    ) -> tuple[list[int], list[HistoryEntry]]:
        rows = self._fetchall(
            """SELECT id, prompt, response FROM historyEntries
            WHERE chat_id = ?;""",
            chat_id,
        )
        return (
            [row[0] for row in rows],
            [HistoryEntry(prompt=row[1], response=row[2]) for row in rows],
        )

    def get_history_entry_paragraphs(
        self,
        entry_id: int,
        user_id: Optional[UserId] = None,
        chat_id: Optional[ChatId] = None,
    ) -> list[RankedParagraph]:
        # Resolve a single document per paragraph that the user can fetch:
        # attached to the chat, owned by the user or shared with them
        rows = self._fetchall(
            """SELECT paragraphEntries.paragraph_id,
                paragraphEntries.query_score,
                paragraphEntries.response_score,
                documents.path, documents.name, documents.id
            FROM paragraphEntries
            JOIN paragraphs ON paragraphEntries.paragraph_id = paragraphs.id
            JOIN documents ON documents.id = (
                SELECT copies.id
                FROM documents AS copies
                LEFT JOIN chatDocuments AS cd
                    ON cd.doc_id = copies.id AND cd.chat_id = ?
                LEFT JOIN sharedDocuments AS sd
                    ON sd.doc_id = copies.id AND sd.user_id = ?
                WHERE copies.hash = paragraphs.doc_hash
                    AND (
                        cd.doc_id IS NOT NULL
                        OR copies.owner_id = ?
                        OR sd.doc_id IS NOT NULL
                    )
                ORDER BY
                    cd.doc_id IS NOT NULL DESC,
                    copies.owner_id = ? DESC,
                    sd.doc_id IS NOT NULL DESC,
                    copies.id
                LIMIT 1
            )
            WHERE paragraphEntries.history_entry_id = ?;""",
            chat_id,
            user_id,
            user_id,
            user_id,
            entry_id,
        )
        return [
            RankedParagraph.from_sourced(
                self._get_document_paragraph(paragraph_id=par_id).add_source(
                    path, name, doc_id
                ),
                query_score=q_score,
                response_score=r_score,
            )
            for par_id, q_score, r_score, path, name, doc_id in rows
        ]

    def contains_chat(self, chat_id: ChatId) -> bool:
        res = self._fetchone(
            """SELECT creator_id FROM chats WHERE uuid = ?;""", chat_id
        )
        return res is not None

    def contains_chat_document(self, chat_id: ChatId, doc_id: DocId):
        res = self._fetchone(
            """SELECT documents.id FROM chatDocuments
                JOIN documents ON documents.id = chatDocuments.doc_id
                WHERE chat_id = ? AND doc_id = ?;""",
            chat_id,
            doc_id,
        )
        return res is not None

    #########
    # Other #
    #########

    def _contains_document_paragraph(self, paragraph_id: ParagraphId) -> bool:
        """
        Checks whether paragraph exists in the storage.

        Parameters
        ----------
        paragraph_id : ParagraphId
            Paragraph ID

        Returns
        -------
        bool
            True if the paragraph exists in the storage
        """
        with self.conn:
            return (
                self._fetchone(
                    "SELECT doc_hash FROM paragraphs WHERE id=?;",
                    paragraph_id,
                )
                is not None
            )

    @check_paragraph(should_exist=True)
    def _get_document_paragraph(self, paragraph_id: ParagraphId) -> Paragraph:
        """
        Retrieves document paragraph.

        Parameters
        ----------
        paragraph_id : ParagraphId
            Paragraph ID

        Returns
        -------
        Paragraph
            Retrieved document paragraph
        """
        with self.conn:
            sentences = self._fetchall(
                "SELECT content FROM sentences WHERE paragraph_id=?;",
                paragraph_id,
            )

            headings = self._fetchall(
                "SELECT content FROM headings WHERE paragraph_id=?;",
                paragraph_id,
            )

            page, bbox_json = self._fetchone(
                "SELECT page, bbox FROM paragraphs WHERE id=?;",
                paragraph_id,
            )

        bbox = BBox(**json.loads(bbox_json)) if bbox_json else None

        return Paragraph(
            headings=headings,
            sentences=sentences,
            page=page,
            bbox=bbox,
        )

    def _fetchall(self, query: str, *args) -> Any:
        """
        Fetches all entries from SQLite database that match the given query.

        Parameters
        ----------
        query : str
            Query for the database
        *args
            Non-keyword arguments for the query

        Returns
        -------
        Any
            Result of the query
        """
        with self.conn:
            res = self.conn.execute(query, args).fetchall()

        if not res:
            return []

        if len(res[0]) == 1:
            return list(map(lambda x: x[0], res))

        return list(res)

    def _fetchone(self, query: str, *args) -> Any:
        """
        Fetches one entry from SQLite database that match the given query.

        Parameters
        ----------
        query : str
            Query for the database
        *args
            Non-keyword arguments for the query

        Returns
        -------
        Any
            Result of the query
        """
        with self.conn:
            res = self.conn.execute(query, args).fetchone()

        if res is None:
            return None
        elif len(res) == 1:
            return res[0]

        return res

    def _create_tables(self):
        """
        Creates tables of the document database.
        """
        sqls = [
            "PRAGMA foreign_keys = ON;",
            "CREATE TABLE IF NOT EXISTS users(id TEXT PRIMARY KEY);",
            """CREATE TABLE IF NOT EXISTS
                chats(
                    uuid TEXT PRIMARY KEY,
                    creator_id TEXT,
                    timestamp TEXT,
                    model TEXT,
                    FOREIGN KEY(creator_id) REFERENCES users(id)
                );""",
            """CREATE TABLE IF NOT EXISTS
                savedChats(
                    id INTEGER PRIMARY KEY,
                    chat_id TEXT,
                    feedback INTEGER,
                    FOREIGN KEY(chat_id) REFERENCES chats(uuid) ON DELETE CASCADE
                );""",  # noqa: E501
            """CREATE TABLE IF NOT EXISTS
                participations(
                    id INTEGER PRIMARY KEY,
                    user_id TEXT,
                    chat_id TEXT,
                    FOREIGN KEY(user_id) REFERENCES users(id) ON DELETE CASCADE,
                    FOREIGN KEY(chat_id) REFERENCES chats(uuid) ON DELETE CASCADE
                );""",  # noqa: E501
            """CREATE TABLE IF NOT EXISTS
                documents(
                    id INTEGER PRIMARY KEY,
                    owner_id TEXT,
                    path TEXT,
                    type TEXT,
                    tag TEXT,
                    name TEXT,
                    hash TEXT,
                    timestamp TEXT,
                    FOREIGN KEY(owner_id) REFERENCES users(id)
                );""",
            """CREATE TABLE IF NOT EXISTS
                components(
                    id INTEGER PRIMARY KEY,
                    name TEXT,
                    doc_id INTEGER,
                    url TEXT,
                    FOREIGN KEY(doc_id) REFERENCES documents(id)
                );""",
            """CREATE TABLE IF NOT EXISTS
                sharedDocuments(
                    id INTEGER PRIMARY KEY,
                    user_id TEXT,
                    doc_id INTEGER,
                    FOREIGN KEY(user_id) REFERENCES users(id) ON DELETE CASCADE,
                    FOREIGN KEY(doc_id) REFERENCES documents(id) ON DELETE CASCADE
                );""",  # noqa: E501
            """CREATE TABLE IF NOT EXISTS
                chatDocuments(
                    id INTEGER PRIMARY KEY,
                    doc_id INTEGER,
                    chat_id TEXT,
                    added_by TEXT,
                    context INTEGER,
                    FOREIGN KEY(doc_id) REFERENCES documents(id) ON DELETE CASCADE,
                    FOREIGN KEY(chat_id) REFERENCES chats(uuid) ON DELETE CASCADE,
                    FOREIGN KEY(added_by) REFERENCES users(id)
                );""",  # noqa: E501
            """CREATE TABLE IF NOT EXISTS
                historyEntries(
                    id INTEGER PRIMARY KEY,
                    chat_id TEXT,
                    user_id TEXT,
                    timestamp TEXT,
                    response TEXT,
                    prompt TEXT,
                    summary TEXT,
                    FOREIGN KEY(chat_id) REFERENCES chats(uuid) ON DELETE SET NULL,
                    FOREIGN KEY(user_id) REFERENCES users(id) ON DELETE SET NULL
                );""",  # noqa: E501
            """CREATE TABLE IF NOT EXISTS
                paragraphEntries(
                    id INTEGER PRIMARY KEY,
                    history_entry_id INTEGER,
                    paragraph_id INTEGER,
                    query_score REAL,
                    response_score REAL,
                    FOREIGN KEY(history_entry_id) REFERENCES historyEntries(id) ON DELETE SET NULL,
                    FOREIGN KEY(paragraph_id) REFERENCES paragraphs(id) ON DELETE SET NULL
                );""",  # noqa: E501
            """CREATE TABLE IF NOT EXISTS
                paragraphs(
                    id INTEGER PRIMARY KEY,
                    doc_hash TEXT,
                    page INTEGER,
                    bbox TEXT
                );""",
            """CREATE TABLE IF NOT EXISTS
                sentences(
                    uuid TEXT PRIMARY KEY,
                    paragraph_id INTEGER,
                    content TEXT,
                    num INTEGER,
                    FOREIGN KEY(paragraph_id) REFERENCES paragraphs(id) ON DELETE CASCADE
                );""",  # noqa: E501
            """CREATE TABLE IF NOT EXISTS
                headings(
                    id INTEGER PRIMARY KEY,
                    paragraph_id INTEGER,
                    content TEXT,
                    FOREIGN KEY(paragraph_id) REFERENCES paragraphs(id) ON DELETE CASCADE
                );""",  # noqa: E501
            """CREATE INDEX IF NOT EXISTS
                creators_idx ON chats(creator_id);""",
            """CREATE UNIQUE INDEX IF NOT EXISTS
                participations_idx ON participations(user_id, chat_id);""",
            """CREATE INDEX IF NOT EXISTS
                owners ON documents(owner_id);""",
            """CREATE UNIQUE INDEX IF NOT EXISTS
                shared_documents_idx ON sharedDocuments(user_id, doc_id);""",
            """CREATE UNIQUE INDEX IF NOT EXISTS
                chat_documents_idx ON chatDocuments(doc_id, chat_id, added_by);""",  # noqa: E501
            """CREATE UNIQUE INDEX IF NOT EXISTS
                history_entries_idx ON historyEntries(id);""",
            """CREATE UNIQUE INDEX IF NOT EXISTS
                paragraph_entries_idx ON paragraphEntries(history_entry_id, paragraph_id);""",  # noqa: E501
            """CREATE INDEX IF NOT EXISTS
                sentences_idx ON sentences(paragraph_id);""",
            """CREATE INDEX IF NOT EXISTS
                headings_idx ON headings(paragraph_id);""",
            """CREATE INDEX IF NOT EXISTS
                paragraphs_idx ON paragraphs(doc_hash);""",
            """CREATE VIEW IF NOT EXISTS
                chatContext AS
                    SELECT uuid, documents.id AS doc_id, path, paragraph_id, chat_id, context FROM sentences
                        JOIN paragraphs ON sentences.paragraph_id=paragraphs.id
                        JOIN documents ON paragraphs.doc_hash=documents.hash
                        JOIN chatDocuments ON documents.id=chatDocuments.doc_id;""",  # noqa: E501
        ]

        with self.conn:
            for sql in sqls:
                self.conn.execute(sql)

            columns = [
                row[1]
                for row in self.conn.execute("PRAGMA table_info(chats);")
            ]
            if "model" not in columns:
                self.conn.execute("ALTER TABLE chats ADD COLUMN model TEXT;")

    def _get_sentence_number(self) -> int:
        """
        Returns the number of rows in the sentences table.

        Returns
        -------
        int
            Last row number in sentences
        """
        return self._fetchone("SELECT count(num) FROM sentences;")
