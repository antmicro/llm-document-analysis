# Copyright (c) 2026 Antmicro <www.antmicro.com>
#
# SPDX-License-Identifier: Apache-2.0


"""
Module for testing `sqlite.py`.
"""

import uuid
from hashlib import md5
from itertools import chain
from pathlib import Path

import pytest

from llm_document_analysis.cli import LOCAL_ID
from llm_document_analysis.extract.formats import Document, Paragraph
from llm_document_analysis.retrieval.storage.base import (
    ChatId,
    DocId,
    UserId,
)
from llm_document_analysis.retrieval.storage.entry import (
    ChatDocumentEntry,
    ChatDocumentInformation,
    ChatDocumentInsertQuery,
    ChatEntry,
    DocumentEntry,
)
from llm_document_analysis.retrieval.storage.exception import (
    ChatAlreadyExistsError,
    ChatNotFoundError,
    DocumentAlreadyExistsError,
    DocumentAlreadyInContextError,
    DocumentAlreadyNotInContextError,
    DocumentNotFoundError,
    HashNotFoundError,
    UserAlreadyExistsError,
    UserNotFoundError,
)
from llm_document_analysis.retrieval.storage.sqlite import SqliteStorage
from llm_document_analysis.tests.conftest import document_samples


def thunk_hash(document: Document) -> str:
    """
    Generates a hash based on document content.

    Parameters
    ----------
    document : Document
        Document for which the hash is to be obtained

    Returns
    -------
    str
        Generated hash
    """
    content = "\n\n".join(
        " > ".join(entry.headings) + "\n" + entry.format()
        for entry in document.entries
    )
    return md5(content.encode("utf-8")).hexdigest()


def document_entries(
    documents: list[Document]
) -> list[tuple[Document, DocumentEntry]]:
    """
    Creates entries for a list of documents.

    Parameters
    ----------
    documents : list[Document]
        List of documents

    Returns
    -------
    list[tuple[Document, DocumentEntry]]
        List of document and entries associated with them
    """
    return [
        (
            doc,
            DocumentEntry(
                id=i,
                path=doc.path,
                owner_id=LOCAL_ID,
                source_type=doc.source_type,
                name=Path(doc.path).name,
                tag=f"doc {i}",
                hash=thunk_hash(doc),
            ),
        )
        for i, doc in enumerate(documents, start=1)
    ]


def storage_with_user() -> SqliteStorage:
    """
    Initializes `SqliteStorage` with a local user.

    Returns
    -------
    SqliteStorage
        Storage instance
    """
    storage = SqliteStorage(":memory:")
    storage.add_user(user_id=LOCAL_ID)
    return storage


def storage_with_documents(
    document_entries: list[tuple[Document, DocumentEntry]],
) -> tuple[SqliteStorage, list[tuple[Document, DocumentEntry]]]:
    """
    Adds documents to storage.

    Parameters
    ----------
    document_entries: list[tuple[Document, DocumentEntry]]
        List of document and entries associated with them

    Returns
    -------
    tuple[SqliteStorage, list[tuple[Document, DocumentEntry]]]
        Storage with documents
    """
    storage = SqliteStorage(":memory:")
    storage.add_user(user_id=LOCAL_ID)

    for _, entry in document_entries:
        storage.add_document(query=entry)

    return storage, document_entries


def storage_with_paragraphs(
    storage_with_documents: tuple[
        SqliteStorage, list[tuple[Document, DocumentEntry]]
    ],
) -> tuple[SqliteStorage, list[tuple[Document, DocumentEntry]]]:
    """
    Adds paragraphs to documents in storage.

    Parameters
    ----------
    storage_with_documents: tuple[
        SqliteStorage, list[tuple[Document, DocumentEntry]]
    ]
        Storage instance with a local user and a list of documents

    Returns
    -------
    tuple[SqliteStorage, list[tuple[Document, DocumentEntry]]]
        Storage with documents and paragraphs
    """
    storage, entries = storage_with_documents
    for doc, entry in entries:
        storage.add_document_paragraphs(
            hash=entry.hash, paragraphs=doc.entries
        )

    return storage, entries


class TestSqliteStorage:
    """
    Class for testing `SqliteStorage`.
    """

    def setup_method(self):
        """
        Defines storage instances and documents used in tests.
        """
        self.document_entries = document_entries(document_samples())
        self.document = self.document_entries[0][0]
        self.document_entry = self.document_entries[0][1]

    def assert_doc_existence(
        self, storage: SqliteStorage, hash: str, exists: bool = True
    ):
        """
        Asserts that document exists or does not exist in the database.

        Parameters
        ----------
        storage : SqliteStorage
            Storage instance
        hash : str
            Document hash
        exists : bool
            Whether document should exist in the database
        """
        if exists:
            assert (
                storage.contains_document_hash(hash) is True
            ), "Expected document to be present in the database"
        else:
            assert (
                storage.contains_document_hash(hash) is False
            ), "Expected document to be absent in the database"

    def assert_doc_content_exists(
        self, storage: SqliteStorage, document: Document, hash: str
    ):
        """
        Asserts that contents of the document are loaded into the database.

        Parameters
        ----------
        storage : SqliteStorage
            Storage instance
        document : Document
            Document to check
        hash : str
            Hash of the document to check
        """
        assert (
            storage.contains_document_hash(hash) is True
        ), "Expected document to be present in the database"

        res = storage.conn.execute(
            """SELECT COUNT(*) FROM paragraphs
                JOIN headings ON paragraphs.id=headings.paragraph_id
                WHERE doc_hash=?;""",
            (hash,),
        ).fetchone()
        assert (
            res is not None
        ), "Expected headings to be present in the database"
        assert (
            sum(len(p.headings) for p in document.entries) == res[0]
        ), "Expected number of headings to match the document"

        res = storage.conn.execute(
            """SELECT COUNT(*) FROM paragraphs
                JOIN sentences ON paragraphs.id=sentences.paragraph_id
                WHERE doc_hash=?;""",
            (hash,),
        ).fetchone()
        assert (
            res is not None
        ), "Expected sentences to be present in the database"
        assert (
            sum(len(p.sentences) for p in document.entries) == res[0]
        ), "Expected number of sentences to match the document"

    def assert_doc_content_not_exists(self, storage: SqliteStorage, hash: str):
        """
        Asserts that contents of the document are absent in the database.

        Requires document record to be present for search reasons.

        Parameters
        ----------
        storage : SqliteStorage
            Storage instance
        hash : str
            Hash of the document to check
        """
        self.assert_doc_existence(storage, hash)

        res = storage.conn.execute(
            """SELECT COUNT(*) FROM documents
                JOIN paragraphs ON documents.hash=paragraphs.doc_hash
                JOIN headings ON paragraphs.id=headings.paragraph_id
                JOIN sentences ON paragraphs.id=sentences.paragraph_id
                WHERE documents.hash=?""",
            (hash,),
        ).fetchone()
        assert res is not None, "Expected database to return the count"
        assert res[0] == 0, "Expected content of the document to be absent"

    def assert_user_existence(
        self, storage: SqliteStorage, user_id: UserId, exists: bool = True
    ):
        """
        Asserts that user exists or does not exist in the database.

        Parameters
        ----------
        storage : SqliteStorage
            Storage instance
        user_id : UserId
            User ID
        exists : bool
            Whether user should exist in the database
        """
        if exists:
            assert (
                storage.contains_user(user_id) is True
            ), "Expected user to be present in the database"
        else:
            assert (
                storage.contains_user(user_id) is False
            ), "Expected user to be absent in the database"

    def assert_chat_existence(
        self, storage: SqliteStorage, chat_id: ChatId, exists: bool = True
    ):
        """
        Asserts that chat exists or does not exist in the database.

        Parameters
        ----------
        storage : SqliteStorage
            Storage instance
        chat_id : ChatId
            Chat ID
        exists : bool
            Whether chat should exist in the database
        """
        if exists:
            assert (
                storage.contains_chat(chat_id) is True
            ), "Expected chat to be present in the database"
        else:
            assert (
                storage.contains_chat(chat_id) is False
            ), "Expected chat to be absent in the database"

    def assert_chat_doc_existence(
        self,
        storage: SqliteStorage,
        chat_id: ChatId,
        doc_id: DocId,
        exists: bool = True,
    ):
        """
        Asserts that chat document exists or does not exist in the database.

        Parameters
        ----------
        storage : SqliteStorage
            Storage instance
        chat_id : ChatId
            Chat ID
        doc_id : DocId
            Document ID
        exists : bool
            Whether chat document should exist in the database
        """
        if exists:
            assert (
                storage.contains_chat_document(chat_id=chat_id, doc_id=doc_id)
                is True
            ), "Expected chat document to be present in the database"
        else:
            assert (
                storage.contains_chat_document(chat_id=chat_id, doc_id=doc_id)
                is False
            ), "Expected chat document to be absent in the database"

    #############
    # Documents #
    #############

    def test_add_document_valid(self):
        """
        Tests addition of a single document.
        Adds one document to the empty database and tests its presence.
        """
        storage = storage_with_user()
        storage.add_document(query=self.document_entry)
        self.assert_doc_existence(storage, self.document_entry.hash)

    def test_add_document_invalid_no_user(self):
        """
        Tests addition of a document for storage with no user.
        """
        storage = SqliteStorage(":memory:")
        with pytest.raises(UserNotFoundError):
            storage.add_document(query=self.document_entry)

    def test_add_document_invalid_repetition(self):
        """
        Tests addition of a document that already exists in the database.
        """
        storage = storage_with_user()
        storage.add_document(query=self.document_entry)
        with pytest.raises(DocumentAlreadyExistsError):
            storage.add_document(query=self.document_entry)

    def test_remove_document_valid(self):
        """
        Tests removal of a document from the database.
        """
        storage = storage_with_user()
        doc_id = storage.add_document(query=self.document_entry)
        self.assert_doc_existence(storage, self.document_entry.hash)

        storage.remove_document(doc_id=doc_id)
        self.assert_doc_existence(
            storage, self.document_entry.hash, exists=False
        )

    def test_remove_document_invalid(self):
        """
        Tests removal of a document that does not exist in the database.
        """
        storage = storage_with_user()
        with pytest.raises(DocumentNotFoundError):
            storage.remove_document(doc_id=0)

    @pytest.mark.parametrize(
        "paragraph, hash",
        chain(
            *[
                [
                    (
                        p,
                        str(
                            uuid.uuid5(
                                uuid.NAMESPACE_DNS, f"docs{d}-paragraph{i}"
                            )
                        ),
                    )
                    for i, p in enumerate(doc.entries)
                ]
                for d, doc in enumerate(document_samples())
            ]
        ),
    )
    def test_add_document_paragraphs(self, paragraph: Paragraph, hash: str):
        """
        Tests addition of a single paragraph.

        Adds single paragraph along with a wrapper document to
        the empty database and tests its presence.

        Parameters
        ----------
        paragraph : Paragraph
            Paragraph to check
        hash : str
            Hash of the wrapper document
        """
        storage = storage_with_user()
        self.document_entry.hash = hash
        storage.add_document(query=self.document_entry)
        storage.add_document_paragraphs(hash=hash, paragraphs=[paragraph])

        sentences = storage.conn.execute(
            """SELECT content FROM paragraphs
                JOIN sentences ON paragraphs.id = sentences.paragraph_id
                WHERE doc_hash=?""",
            (hash,),
        ).fetchall()
        sentences = [s[0] for s in sentences]
        assert len(sentences) == len(
            paragraph.sentences
        ), "Expected number of sentences to match the document"
        assert frozenset(sentences) == frozenset(
            paragraph.sentences
        ), "Expected retrieved sentences to match initial sentences"

        headings = storage.conn.execute(
            """SELECT content FROM paragraphs
                JOIN headings ON paragraphs.id = headings.paragraph_id
                WHERE doc_hash=?""",
            (hash,),
        ).fetchall()
        headings = [h[0] for h in headings]
        assert len(headings) == len(
            paragraph.headings
        ), "Expected number of headings to match the document"
        assert frozenset(headings) == frozenset(
            paragraph.headings
        ), "Expected retrieved headings to match initial headings"

    def test_remove_document_paragraphs_valid(self):
        """
        Tests removal of a document paragraph.
        """
        storage = storage_with_documents(self.document_entries)
        storage, ((_, entry_to_remove), *_) = storage_with_paragraphs(storage)
        storage.remove_document_paragraphs(hash=entry_to_remove.hash)
        self.assert_doc_content_not_exists(storage, entry_to_remove.hash)
        for document, entry in self.document_entries:
            if entry == entry_to_remove:
                continue
            self.assert_doc_content_exists(storage, document, entry.hash)

    def test_update_document_hash(self):
        """
        Tests updating document hash.
        """
        storage = storage_with_user()
        doc_id = storage.add_document(query=self.document_entry)
        self.assert_doc_existence(storage, self.document_entry.hash)

        storage.update_document_hash(hash="new_hash", doc_id=doc_id)
        self.assert_doc_existence(storage, "new_hash")

    def test_update_document_hash_invalid(self):
        """
        Tests updating hash of a document that does not exist in the database.
        """
        storage = storage_with_user()
        with pytest.raises(DocumentNotFoundError):
            storage.update_document_hash(hash="", doc_id=-1)

    def test_get_document_entry(self):
        """
        Tests getting document entry from document ID.
        """
        storage = storage_with_user()
        doc_id = storage.add_document(query=self.document_entry)
        self.assert_doc_existence(storage, self.document_entry.hash)

        result_entry = storage.get_document_entry(doc_id)
        expected_entry = self.document_entry
        expected_entry.id = doc_id
        assert (
            result_entry == self.document_entry
        ), "Expected obtained document entry to match the sample"

    def test_get_document_entry_invalid(self):
        """
        Tests getting document entry of a document
        that does not exist in the database.
        """
        storage, _ = storage_with_documents(self.document_entries)
        with pytest.raises(DocumentNotFoundError):
            storage.get_document_entry(-1)

    def test_get_document_type_by_hash(self):
        """
        Tests getting type of a document based on the hash.
        """
        storage, _ = storage_with_documents(self.document_entries)
        doc_type = storage.get_document_type_by_hash(
            hash=self.document_entry.hash
        )
        assert (
            doc_type == self.document_entry.source_type
        ), "Expected obtained document type to match the sample"

    def test_get_document_type_by_hash_invalid(self):
        """
        Tests getting type of a document that does not exist in the database.
        """
        storage, _ = storage_with_documents(self.document_entries)
        with pytest.raises(HashNotFoundError):
            storage.get_document_type_by_hash(hash="")

    def test_get_document_sentence_uuids_by_hash_valid(self):
        """
        Tests retrieval of sentence UUIDs by the hash of the document.

        Adds documents and checks whether their UUIDs match
        the retrieved UUIDs.

        Parameters
        ----------
        hashes : List[str]
            Documents to use represented by their hash
        """
        storage = storage_with_documents(self.document_entries)
        storage, entries = storage_with_paragraphs(storage)

        for entry in entries:
            uuids = storage.conn.execute(
                """SELECT uuid FROM paragraphs
                    JOIN sentences ON paragraphs.id = sentences.paragraph_id
                    WHERE doc_hash=?""",
                (entry[1].hash,),
            )
            retrieved_uuids = storage.get_document_sentence_uuids_by_hash(
                hash=entry[1].hash
            )
            uuids = [uuid[0] for uuid in uuids]
            assert frozenset(uuids) == frozenset(
                retrieved_uuids
            ), "Expected retrieved UUIDs to match initial UUIDs"

    #########
    # Users #
    #########

    def test_add_user(self):
        """
        Tests adding a user to the database.
        """
        storage = storage_with_user()
        storage.add_user(user_id="second_user")
        self.assert_user_existence(storage, "second_user")

    def test_add_user_already_exists(self):
        """
        Tests adding a user to the database when the user already exists.
        """
        storage = storage_with_user()
        with pytest.raises(UserAlreadyExistsError):
            storage.add_user(user_id=LOCAL_ID)

    def test_remove_user(self):
        """
        Tests removing a user from the database.
        """
        storage = storage_with_user()
        self.assert_user_existence(storage, LOCAL_ID)
        storage.remove_user(user_id=LOCAL_ID)
        self.assert_user_existence(storage, LOCAL_ID, exists=False)

    def test_remove_user_invalid(self):
        """
        Tests removing a user from the database when the user does not exist.
        """
        storage = storage_with_user()
        with pytest.raises(UserNotFoundError):
            storage.remove_user(user_id="")

    def test_get_user_document_entries(self):
        """
        Tests getting documents entries associated with the provided user.
        """
        storage, _ = storage_with_documents(self.document_entries)
        obtained_entries = storage.get_user_document_entries(user_id=LOCAL_ID)
        expected_entries = [entry for _, entry in self.document_entries]
        assert (
            obtained_entries == expected_entries
        ), "Expected document entries to match the sample"

    def test_get_user_document_entries_invalid(self):
        """
        Tests getting documents entries associated with the provided user
        when the user is not present in the database.
        """
        storage, _ = storage_with_documents(self.document_entries)
        with pytest.raises(UserNotFoundError):
            storage.get_user_document_entries(user_id="")

    def test_get_user_tags(self):
        """
        Tests getting tags of documents owned by the given user.
        """
        storage, _ = storage_with_documents(self.document_entries)

        tags = storage.get_user_tags(user_id=LOCAL_ID)
        expected = set([entry[1].tag for entry in self.document_entries])

        assert tags == expected, "Expected obtained tags to match the sample"

    def test_get_user_tags_invalid(self):
        """
        Tests getting tags of the documents associated with the provided user
        when the user is not present in the database.
        """
        storage, _ = storage_with_documents(self.document_entries)
        with pytest.raises(UserNotFoundError):
            storage.get_user_tags(user_id="")

    #########
    # Chats #
    #########

    def test_add_chat(self):
        """
        Tests adding a chat to the database.
        """
        storage = storage_with_user()
        storage.add_chat(chat_id=LOCAL_ID, user_id=LOCAL_ID)
        self.assert_chat_existence(storage, LOCAL_ID)

    def test_add_chat_invalid_user(self):
        """
        Tests adding a chat to the database when the user does not exist.
        """
        storage = storage_with_user()
        with pytest.raises(UserNotFoundError):
            storage.add_chat(chat_id="", user_id="")

    def test_add_chat_already_exists(self):
        """
        Tests adding a chat to the database when the chat already exists.
        """
        storage = storage_with_user()
        storage.add_chat(chat_id=LOCAL_ID, user_id=LOCAL_ID)
        with pytest.raises(ChatAlreadyExistsError):
            storage.add_chat(chat_id=LOCAL_ID, user_id=LOCAL_ID)

    def test_remove_chat(self):
        """
        Tests removing a chat from the database.
        """
        storage = storage_with_user()
        storage.add_chat(chat_id=LOCAL_ID, user_id=LOCAL_ID)
        self.assert_chat_existence(storage, LOCAL_ID)

        storage.remove_chat(chat_id=LOCAL_ID)
        self.assert_chat_existence(storage, LOCAL_ID, exists=False)

    def test_remove_chat_invalid(self):
        """
        Tests adding a document to the chat when the chat does not exist.
        """
        storage = storage_with_user()
        with pytest.raises(ChatNotFoundError):
            storage.remove_chat(chat_id="")

    def test_add_chat_document(self):
        """
        Tests adding a document to the chat.
        """
        storage = storage_with_user()
        storage.add_chat(chat_id=LOCAL_ID, user_id=LOCAL_ID)
        self.assert_chat_existence(storage, LOCAL_ID)
        doc_id = storage.add_document(query=self.document_entry)
        self.assert_doc_existence(storage, self.document_entry.hash)

        query = ChatDocumentInsertQuery(
            doc_id=doc_id, chat_id=LOCAL_ID, added_by=LOCAL_ID, context=False
        )
        storage.add_chat_document(chat_query=query)
        self.assert_chat_doc_existence(storage, LOCAL_ID, doc_id)

    def test_add_chat_document_invalid_user(self):
        """
        Tests adding a document to the chat when the user does not exist.
        """
        storage = storage_with_user()
        storage.add_chat(chat_id=LOCAL_ID, user_id=LOCAL_ID)
        self.assert_chat_existence(storage, LOCAL_ID)
        storage.add_document(query=self.document_entry)
        self.assert_doc_existence(storage, self.document_entry.hash)
        query = ChatDocumentInsertQuery(
            doc_id=self.document_entry.id,
            chat_id=LOCAL_ID,
            added_by="",
            context=False,
        )
        with pytest.raises(UserNotFoundError):
            storage.add_chat_document(chat_query=query)

    def test_add_chat_document_invalid_chat(self):
        """
        Tests adding a document to the chat when the chat does not exist.
        """
        storage = storage_with_user()
        storage.add_document(query=self.document_entry)
        self.assert_doc_existence(storage, self.document_entry.hash)
        query = ChatDocumentInsertQuery(
            doc_id=self.document_entry.id,
            chat_id="",
            added_by=LOCAL_ID,
            context=False,
        )
        with pytest.raises(ChatNotFoundError):
            storage.add_chat_document(chat_query=query)

    def test_remove_chat_document(self):
        """
        Tests removing a document from the chat.
        """
        storage = storage_with_user()
        storage.add_chat(chat_id=LOCAL_ID, user_id=LOCAL_ID)
        self.assert_chat_existence(storage, LOCAL_ID)
        doc_id = storage.add_document(query=self.document_entry)
        self.assert_doc_existence(storage, self.document_entry.hash)
        query = ChatDocumentInsertQuery(
            doc_id=doc_id, chat_id=LOCAL_ID, added_by=LOCAL_ID, context=False
        )
        storage.add_chat_document(chat_query=query)
        self.assert_chat_doc_existence(storage, LOCAL_ID, doc_id)

        storage.remove_chat_document(chat_id=LOCAL_ID, doc_id=doc_id)
        self.assert_chat_doc_existence(storage, LOCAL_ID, doc_id, exists=False)

    def test_remove_chat_document_invalid_document(self):
        """
        Tests removing a document from the chat
        when the document does not exist.
        """
        storage = storage_with_user()
        storage.add_chat(chat_id=LOCAL_ID, user_id=LOCAL_ID)
        self.assert_chat_existence(storage, LOCAL_ID)

        with pytest.raises(DocumentNotFoundError):
            storage.remove_chat_document(chat_id=LOCAL_ID, doc_id=-1)

    def test_remove_chat_document_invalid_chat(self):
        """
        Tests removing a document from a non-existent chat.
        """
        storage = storage_with_user()
        doc_id = storage.add_document(query=self.document_entry)
        self.assert_doc_existence(storage, self.document_entry.hash)

        with pytest.raises(ChatNotFoundError):
            storage.remove_chat_document(chat_id=LOCAL_ID, doc_id=doc_id)

    def test_add_chat_context_document(self):
        """
        Tests adding a document to the chat context.
        """
        storage, _ = storage_with_documents(self.document_entries)
        storage.add_chat(chat_id=LOCAL_ID, user_id=LOCAL_ID)
        self.assert_chat_existence(storage, LOCAL_ID)
        query = ChatDocumentInsertQuery(
            doc_id=1, chat_id=LOCAL_ID, added_by=LOCAL_ID, context=False
        )
        storage.add_chat_document(chat_query=query)
        self.assert_chat_doc_existence(storage, LOCAL_ID, 1)

        storage.add_chat_context_document(chat_id=LOCAL_ID, doc_id=1)
        context = storage._fetchall(
            """SELECT doc_id FROM chatDocuments
                WHERE chat_id = ? AND context = 1;""",
            LOCAL_ID,
        )
        assert 1 in context, "Expected document to be in the context"

    def test_add_chat_context_document_invalid(self):
        """
        Tests adding a document to the chat context
        when the document had already been added.
        """
        storage, _ = storage_with_documents(self.document_entries)
        storage.add_chat(chat_id=LOCAL_ID, user_id=LOCAL_ID)
        self.assert_chat_existence(storage, LOCAL_ID)
        query = ChatDocumentInsertQuery(
            doc_id=1, chat_id=LOCAL_ID, added_by=LOCAL_ID, context=True
        )
        storage.add_chat_document(chat_query=query)
        self.assert_chat_doc_existence(storage, LOCAL_ID, 1)

        with pytest.raises(DocumentAlreadyInContextError):
            storage.add_chat_context_document(chat_id=LOCAL_ID, doc_id=1)

    def test_remove_chat_context_document(self):
        """
        Tests removing a document from the chat context.
        """
        storage, _ = storage_with_documents(self.document_entries)
        storage.add_chat(chat_id=LOCAL_ID, user_id=LOCAL_ID)
        self.assert_chat_existence(storage, LOCAL_ID)
        query = ChatDocumentInsertQuery(
            doc_id=1, chat_id=LOCAL_ID, added_by=LOCAL_ID, context=True
        )
        storage.add_chat_document(chat_query=query)
        self.assert_chat_doc_existence(storage, LOCAL_ID, 1)

        storage.remove_chat_context_document(chat_id=LOCAL_ID, doc_id=1)
        context = storage._fetchall(
            """SELECT doc_id FROM chatDocuments
                WHERE chat_id = ? AND context = 0;""",
            LOCAL_ID,
        )
        assert 1 in context, "Expected document not to be in the context"

    def test_remove_chat_context_document_invalid(self):
        """
        Tests removing a document from the chat context.
        when the document is not in the context.
        """
        storage, _ = storage_with_documents(self.document_entries)
        storage.add_chat(chat_id=LOCAL_ID, user_id=LOCAL_ID)
        self.assert_chat_existence(storage, LOCAL_ID)
        query = ChatDocumentInsertQuery(
            doc_id=1, chat_id=LOCAL_ID, added_by=LOCAL_ID, context=False
        )
        storage.add_chat_document(chat_query=query)
        self.assert_chat_doc_existence(storage, LOCAL_ID, 1)

        with pytest.raises(DocumentAlreadyNotInContextError):
            storage.remove_chat_context_document(chat_id=LOCAL_ID, doc_id=1)

    def test_get_chat_document(self):
        """
        Tests getting a chat document based on chat ID and document ID.
        """
        storage = storage_with_documents(self.document_entries)
        storage, _ = storage_with_paragraphs(storage)
        storage.add_chat(chat_id=LOCAL_ID, user_id=LOCAL_ID)
        self.assert_chat_existence(storage, LOCAL_ID)
        query = ChatDocumentInsertQuery(
            doc_id=1, chat_id=LOCAL_ID, added_by=LOCAL_ID, context=False
        )
        storage.add_chat_document(chat_query=query)
        self.assert_chat_doc_existence(storage, LOCAL_ID, 1)

        doc = storage.get_chat_document(chat_id=LOCAL_ID, doc_id=1)
        assert (
            doc == self.document
        ), "Expected obtained document to match the sample"

    def test_get_chat_entry(self):
        """
        Tests getting a chat entry based on chat ID.
        """
        storage, _ = storage_with_documents(self.document_entries)
        storage.add_chat(chat_id=LOCAL_ID, user_id=LOCAL_ID)
        self.assert_chat_existence(storage, LOCAL_ID)

        expected = ChatEntry(uuid=LOCAL_ID, creator_id=LOCAL_ID)
        obtained = storage.get_chat_entry(chat_id=LOCAL_ID)
        assert (
            obtained == expected
        ), "Expected obtained chat entry to match the sample"

    def test_set_chat_model(self):
        """
        Tests that the model selected in a chat is stored.
        """
        storage = storage_with_user()
        storage.add_chat(chat_id=LOCAL_ID, user_id=LOCAL_ID)
        assert storage.get_chat_entry(chat_id=LOCAL_ID).model is None

        storage.set_chat_model(chat_id=LOCAL_ID, model="model")
        obtained = storage.get_chat_entry(chat_id=LOCAL_ID).model
        assert obtained == "model", "Expected the stored model"

    def test_get_chat_entry_invalid(self):
        """
        Tests getting a chat entry based on a non-existent chat ID.
        """
        storage, _ = storage_with_documents(self.document_entries)

        with pytest.raises(ChatNotFoundError):
            storage.get_chat_entry(chat_id="")

    def test_get_chat_context(self):
        """
        Tests getting sentences from documents in the chat context.
        """
        storage = storage_with_documents(self.document_entries)
        storage, entries = storage_with_paragraphs(storage)
        storage.add_chat(chat_id=LOCAL_ID, user_id=LOCAL_ID)
        self.assert_chat_existence(storage, LOCAL_ID)

        # Take even number of documents
        n_half = len(entries) // 2
        entries = entries[: n_half * 2]

        # Add half of the documents to context
        in_context, not_in_context = entries[:n_half], entries[n_half:]

        expected_uuids = []
        for entry in in_context:
            query = ChatDocumentInsertQuery(
                doc_id=entry[1].id,
                chat_id=LOCAL_ID,
                added_by=LOCAL_ID,
                context=True,
            )
            storage.add_chat_document(chat_query=query)
            self.assert_chat_doc_existence(storage, LOCAL_ID, entry[1].id)

            uuids = storage.conn.execute(
                """SELECT uuid FROM paragraphs
                    JOIN sentences ON paragraphs.id = sentences.paragraph_id
                    WHERE doc_hash=?""",
                (entry[1].hash,),
            )
            uuids = [uuid[0] for uuid in uuids]
            expected_uuids.extend(uuids)

        for entry in not_in_context:
            query = ChatDocumentInsertQuery(
                doc_id=entry[1].id,
                chat_id=LOCAL_ID,
                added_by=LOCAL_ID,
                context=False,
            )
            storage.add_chat_document(chat_query=query)
            self.assert_chat_doc_existence(storage, LOCAL_ID, entry[1].id)

        context = storage.get_chat_context(chat_id=LOCAL_ID)
        assert frozenset(expected_uuids) == frozenset(
            context
        ), "Expected retrieved UUIDs to match initial UUIDs"

    def test_get_chat_document_entry(self):
        """
        Tests getting a chat document entry.
        """
        storage, _ = storage_with_documents(self.document_entries)
        storage.add_chat(chat_id=LOCAL_ID, user_id=LOCAL_ID)
        self.assert_chat_existence(storage, LOCAL_ID)
        query = ChatDocumentInsertQuery(
            doc_id=1, chat_id=LOCAL_ID, added_by=LOCAL_ID, context=False
        )
        storage.add_chat_document(chat_query=query)
        self.assert_chat_doc_existence(storage, LOCAL_ID, 1)

        expected = ChatDocumentEntry(
            id=1,
            doc_id=query.doc_id,
            chat_id=query.chat_id,
            added_by=query.added_by,
            context=query.context,
        )
        entry = storage.get_chat_document_entry(chat_id=LOCAL_ID, doc_id=1)
        assert entry == expected, "Expected obtained entry to match the sample"

    def test_get_chat_documents_information(self):
        """
        Tests getting sentences from documents in the chat context.
        """
        storage = storage_with_documents(self.document_entries)
        storage, entries = storage_with_paragraphs(storage)
        storage.add_chat(chat_id=LOCAL_ID, user_id=LOCAL_ID)
        self.assert_chat_existence(storage, LOCAL_ID)

        expected = []
        for i, entry in enumerate(entries):
            query = ChatDocumentInsertQuery(
                doc_id=entry[1].id,
                chat_id=LOCAL_ID,
                added_by=LOCAL_ID,
                context=True,
            )
            storage.add_chat_document(chat_query=query)
            self.assert_chat_doc_existence(storage, LOCAL_ID, entry[1].id)

            expected.append(
                ChatDocumentInformation(
                    document=DocumentEntry(
                        path=entry[1].path,
                        owner_id=entry[1].owner_id,
                        source_type=entry[1].source_type,
                        tag=entry[1].tag,
                        name=entry[1].name,
                        hash=entry[1].hash,
                        id=i + 1,
                    ),
                    chat=ChatDocumentEntry(
                        chat_id=LOCAL_ID,
                        added_by=LOCAL_ID,
                        context=True,
                        doc_id=i + 1,
                        id=i + 1,
                    ),
                )
            )

        information = storage.get_chat_documents_information(chat_id=LOCAL_ID)

        for e, i in zip(expected, information):
            assert (
                e == i
            ), "Expected chat document information to match the sample"

    def test_get_chat_document_by_sentence(self):
        """
        Tests getting a chat document based on a sentence UUID.
        """
        storage = storage_with_documents(self.document_entries)
        storage, _ = storage_with_paragraphs(storage)
        storage.add_chat(chat_id=LOCAL_ID, user_id=LOCAL_ID)
        self.assert_chat_existence(storage, LOCAL_ID)
        query = ChatDocumentInsertQuery(
            doc_id=1, chat_id=LOCAL_ID, added_by=LOCAL_ID, context=False
        )
        storage.add_chat_document(chat_query=query)
        self.assert_chat_doc_existence(storage, LOCAL_ID, 1)

        uuid = storage.conn.execute(
            """SELECT uuid FROM paragraphs
                JOIN sentences ON paragraphs.id = sentences.paragraph_id
                WHERE doc_hash=?""",
            (self.document_entry.hash,),
        ).fetchone()[0]

        doc = storage.get_chat_document_by_sentence(
            sentence_id=uuid, chat_id=LOCAL_ID
        )
        assert (
            doc == self.document
        ), "Expected obtained document to match the sample"

    def test_get_chat_document_by_sentence_invalid(self):
        """
        Tests getting a chat document based on a non-existent sentence UUID.
        """
        storage = storage_with_documents(self.document_entries)
        storage, _ = storage_with_paragraphs(storage)
        storage.add_chat(chat_id=LOCAL_ID, user_id=LOCAL_ID)
        self.assert_chat_existence(storage, LOCAL_ID)
        query = ChatDocumentInsertQuery(
            doc_id=1, chat_id=LOCAL_ID, added_by=LOCAL_ID, context=False
        )
        storage.add_chat_document(chat_query=query)
        self.assert_chat_doc_existence(storage, LOCAL_ID, 1)

        with pytest.raises(DocumentNotFoundError):
            storage.get_chat_document_by_sentence(
                sentence_id="", chat_id=LOCAL_ID
            )

    def test_get_chat_sentence_uuids(self):
        """
        Tests getting sentences from chat documents.
        """
        storage = storage_with_documents(self.document_entries)
        storage, entries = storage_with_paragraphs(storage)
        storage.add_chat(chat_id=LOCAL_ID, user_id=LOCAL_ID)
        self.assert_chat_existence(storage, LOCAL_ID)

        expected_uuids = []
        for entry in entries:
            query = ChatDocumentInsertQuery(
                doc_id=entry[1].id,
                chat_id=LOCAL_ID,
                added_by=LOCAL_ID,
                context=True,
            )
            storage.add_chat_document(chat_query=query)
            self.assert_chat_doc_existence(storage, LOCAL_ID, entry[1].id)

            uuids = storage.conn.execute(
                """SELECT uuid FROM paragraphs
                    JOIN sentences ON paragraphs.id = sentences.paragraph_id
                    WHERE doc_hash=?""",
                (entry[1].hash,),
            )
            uuids = [uuid[0] for uuid in uuids]
            expected_uuids.extend(uuids)

        context = storage.get_chat_sentence_uuids(
            chat_id=LOCAL_ID, context=False
        )
        assert frozenset(expected_uuids) == frozenset(
            context
        ), "Expected retrieved UUIDs to match initial UUIDs"

    def test_get_chat_paragraph(self):
        """
        Tests getting a chat paragraph based on paragraph ID.
        """
        storage = storage_with_documents(self.document_entries)
        storage, _ = storage_with_paragraphs(storage)
        storage.add_chat(chat_id=LOCAL_ID, user_id=LOCAL_ID)
        self.assert_chat_existence(storage, LOCAL_ID)

        query = ChatDocumentInsertQuery(
            doc_id=1, chat_id=LOCAL_ID, added_by=LOCAL_ID, context=True
        )
        storage.add_chat_document(chat_query=query)
        self.assert_chat_doc_existence(storage, LOCAL_ID, 1)

        paragraph = storage.get_chat_paragraph(
            paragraph_id=1, chat_id=LOCAL_ID
        )
        assert (
            paragraph == self.document.entries[0]
        ), "Expected obtained paragraph to match the sample"

    def test_get_chat_unique_paragraphs(self):
        """
        Tests getting unique chat paragraphs based on sentence UUIDs.
        """
        storage = storage_with_documents(self.document_entries)
        storage, entries = storage_with_paragraphs(storage)
        storage.add_chat(chat_id=LOCAL_ID, user_id=LOCAL_ID)
        self.assert_chat_existence(storage, LOCAL_ID)

        # Add all documents to context
        for entry in entries:
            query = ChatDocumentInsertQuery(
                doc_id=entry[1].id,
                chat_id=LOCAL_ID,
                added_by=LOCAL_ID,
                context=True,
            )
            storage.add_chat_document(chat_query=query)
            self.assert_chat_doc_existence(storage, LOCAL_ID, entry[1].id)

        # Get uuids from first document
        uuids = storage.conn.execute(
            """SELECT uuid FROM paragraphs
                JOIN sentences ON paragraphs.id = sentences.paragraph_id
                WHERE doc_hash=?""",
            (self.document_entry.hash,),
        )
        uuids = [uuid[0] for uuid in uuids]

        # Expect paragraphs from first document
        paragraphs = [
            p
            for _, p in storage.get_chat_unique_paragraphs(
                sentence_ids=uuids, chat_id=LOCAL_ID
            )
        ]
        assert (
            paragraphs == self.document.entries
        ), "Expected obtained paragraphs to match the sample"

    def test_get_chat_unique_sentences(self):
        """
        Tests getting unique chat sentences based on sentence UUIDs.
        The sentences are wrapped in a paragraph object
        and can belong to multiple paragraphs.
        """
        storage = storage_with_documents(self.document_entries)
        storage, entries = storage_with_paragraphs(storage)
        storage.add_chat(chat_id=LOCAL_ID, user_id=LOCAL_ID)
        self.assert_chat_existence(storage, LOCAL_ID)

        # Add all documents to context
        for entry in entries:
            query = ChatDocumentInsertQuery(
                doc_id=entry[1].id,
                chat_id=LOCAL_ID,
                added_by=LOCAL_ID,
                context=True,
            )
            storage.add_chat_document(chat_query=query)
            self.assert_chat_doc_existence(storage, LOCAL_ID, entry[1].id)

        # Get first sentence from the first document
        uuid = storage.conn.execute(
            """SELECT uuid FROM paragraphs
                JOIN sentences ON paragraphs.id = sentences.paragraph_id
                WHERE doc_hash=?""",
            (self.document_entry.hash,),
        ).fetchone()[0]

        # Expect all sentences from the first document
        sentences = []
        for p in self.document.entries:
            sentences.extend(p.sentences)
        expected = [self.document.entries[0]]
        expected[0].sentences = sentences

        paragraphs = [
            p
            for _, p in storage.get_chat_unique_sentences(
                sentence_ids=[uuid], chat_id=LOCAL_ID, before=4, after=4
            )
        ]
        assert (
            paragraphs == expected
        ), "Expected obtained sentences to match the sample"

    def test_get_chat_unique_sentences_from_paragraph(self):
        """
        Tests getting unique chat sentences based on sentence UUIDs.
        The sentences are wrapped in a paragraph object
        and can only belong to a single paragraph.
        """
        storage = storage_with_documents(self.document_entries)
        storage, entries = storage_with_paragraphs(storage)
        storage.add_chat(chat_id=LOCAL_ID, user_id=LOCAL_ID)
        self.assert_chat_existence(storage, LOCAL_ID)

        # Add all documents to context
        for entry in entries:
            query = ChatDocumentInsertQuery(
                doc_id=entry[1].id,
                chat_id=LOCAL_ID,
                added_by=LOCAL_ID,
                context=True,
            )
            storage.add_chat_document(chat_query=query)
            self.assert_chat_doc_existence(storage, LOCAL_ID, entry[1].id)

        # Get first sentence from the first document
        uuid = storage.conn.execute(
            """SELECT uuid FROM paragraphs
                JOIN sentences ON paragraphs.id = sentences.paragraph_id
                WHERE doc_hash=?""",
            (self.document_entry.hash,),
        ).fetchone()[0]

        # Expect all sentences from the first paragraph
        expected = [self.document.entries[0]]
        paragraphs = [
            p
            for _, p in storage.get_chat_unique_sentences_from_paragraph(
                sentence_ids=[uuid], chat_id=LOCAL_ID, before=4, after=4
            )
        ]
        assert (
            paragraphs == expected
        ), "Expected obtained sentences to match the sample"

    def test_get_chat_tags(self):
        """
        Tests getting tags of chat documents.
        """
        storage = storage_with_documents(self.document_entries)
        storage, entries = storage_with_paragraphs(storage)
        storage.add_chat(chat_id=LOCAL_ID, user_id=LOCAL_ID)
        self.assert_chat_existence(storage, LOCAL_ID)

        for entry in entries:
            query = ChatDocumentInsertQuery(
                doc_id=entry[1].id,
                chat_id=LOCAL_ID,
                added_by=LOCAL_ID,
                context=True,
            )
            storage.add_chat_document(chat_query=query)
            self.assert_chat_doc_existence(storage, LOCAL_ID, entry[1].id)

        tags = storage.get_chat_tags(chat_id=LOCAL_ID)
        expected = set([entry[1].tag for entry in self.document_entries])

        assert tags == expected, "Expected obtained tags to match the sample"
