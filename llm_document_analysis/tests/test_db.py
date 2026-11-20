# Copyright (c) 2026 Antmicro <www.antmicro.com>
#
# SPDX-License-Identifier: Apache-2.0


"""
Module for testing `db.py`.
"""

import random
from hashlib import md5
from itertools import chain
from pathlib import Path
from typing import List
from unittest.mock import Mock, patch

import pytest
from qdrant_client import models

from llm_document_analysis.db import Database, DocumentInsertQueryDB
from llm_document_analysis.extract.formats import Document
from llm_document_analysis.retrieval.simple import SimpleRetriever
from llm_document_analysis.retrieval.storage.entry import (
    ChatDocumentInsertQuery,
)
from llm_document_analysis.retrieval.storage.exception import (
    DocumentNotFoundError,
)


@pytest.fixture()
def temp_documents(tmp_path: Path, documents: List[Document]):
    """
    Fixture that creates temporary file for each document.

    Parameters
    ----------
    tmp_path : Path
        Fixture with temporary directory
    documents : List[Document]
        Fixture with documents

    Returns
    -------
    List[Document]
        Documents with changed paths
    """
    for doc in documents:
        path = tmp_path / doc.path.removeprefix("/")
        path.parent.mkdir(parents=True)
        path.touch()
        doc.path = str(path)
    return documents


class TestDatabase:
    """Class for testing `Database`."""

    def get_document_hash(self, doc: Document) -> str:
        """
        Computes hash for a given document.

        It is only an approximation, because actual hash
        is computed based on the source file, not formatted document.

        Parameters
        ----------
        doc : Document
            Document to hash

        Returns
        -------
        str
            Hash of the document
        """
        content = "\n\n".join(
            " > ".join(entry.headings) + "\n" + entry.format()
            for entry in doc.entries
        )

        return md5(content.encode("utf-8")).hexdigest()

    def get_db_uuids(self, db: Database, doc: Document) -> List[str]:
        """
        Extracts sentence UUIDs from the retriever for a given document.

        Parameters
        ----------
        retriever : SimpleRetriever
            Retriever for database operations
        doc : Document
            Document for which sentences should be returned

        Returns
        -------
        List[str]
            A list of UUIDs
        """
        res = db.storage.conn.execute(
            """SELECT sentences.uuid FROM documents
                JOIN paragraphs ON documents.hash=paragraphs.doc_hash
                JOIN sentences ON paragraphs.id=sentences.paragraph_id
                WHERE documents.path=?""",
            (doc.path,),
        ).fetchall()
        return list(map(lambda x: x[0], res))

    def assert_empty(self, db: Database):
        """
        Asserts that the SQLite and Qdrant databases are empty.

        Parameters
        ----------
        retriever : SimpleRetriever
            Retriever for database operations
        """
        res = db.storage.conn.execute(
            """SELECT * FROM documents;""",
        ).fetchall()
        assert not res, "Expected database to not contain document information"

        res = db.storage.conn.execute(
            """SELECT sentences.uuid FROM documents
                JOIN paragraphs ON documents.hash=paragraphs.doc_hash
                JOIN sentences ON paragraphs.id=sentences.paragraph_id;""",
        ).fetchall()
        assert not res, "Expected database to not contain context information"

        res = db.retriever.conn.client.scroll(
            collection_name=db.retriever.conn.collection,
            scroll_filter=models.Filter(must=[]),
        )[0]
        assert not res, "Expected context to be empty"

    def assert_docs_content(self, db: Database, docs: List[Document]):
        """
        Asserts that the content of the given documents is in both SQLite
        and Qdrant databases.

        Parameters
        ----------
        retriever : SimpleRetriever
            Retriever for database operations
        docs : List[Document]
            A list of documents to check
        """
        docs_uuids = []
        for doc in docs:
            n_sentences = len(list(chain(*[p.sentences for p in doc.entries])))

            # SQLite
            db_uuids = self.get_db_uuids(db, doc)
            assert db_uuids, "Expected sentences to be present in the database"
            assert len(db_uuids) == n_sentences, (
                "Expected number of sentences to match "
                "the number of sentences in the database"
            )

            # Qdrant
            records = db.retriever.conn.client.retrieve(
                collection_name=db.retriever.conn.collection, ids=db_uuids
            )
            qdrant_uuids = [record.id for record in records]
            assert records, "Expected sentences to be present in the context"
            assert len(qdrant_uuids) == n_sentences, (
                "Expected number of sentences to match "
                "the number of sentences in the context"
            )

            # Compare UUIDs
            assert frozenset(db_uuids) == frozenset(qdrant_uuids), (
                "Expected sentences in database to have "
                "the same UUIDs as sentences in context"
            )
            docs_uuids.append(db_uuids)
        return docs_uuids

    def assert_docs_no_content(
        self,
        db: Database,
        docs: List[Document],
        saved_uuids: List[List[str]],
    ):
        """
        Asserts that the content of the documents is not presnt in both SQLite
        and Qdrant databases.

        Parameters
        ----------
        retriever : SimpleRetriever
            Retriever for dataabse operations
        docs : List[Document]
            A list of documents to check
        saved_uuids : List[List[str]]
            Sentence UUIDs that were previously assigned to each document
        """
        for doc, uuids in zip(docs, saved_uuids):
            # SQLite
            db_uuids = self.get_db_uuids(db, doc)
            assert (
                not db_uuids
            ), "Expected sentences to be absent in the database"

            # Qdrant
            records = db.retriever.conn.client.retrieve(
                collection_name=db.retriever.conn.collection, ids=uuids
            )
            assert (
                not records
            ), "Expected sentences to be absent in the context"

    def assert_sentences_sqlite(
        self, db: Database, doc: Document
    ) -> List[str]:
        """
        Asserts that number of sentences in the document matches
        the number of sentences in SQLite database.

        Parameters
        ----------
        retriever : SimpleRetriever
            Retriever with SQLite database
        doc : Document
            Document to check

        Returns
        -------
        List[str]
            UUIDs of sentences
        """
        res = db.storage.conn.execute(
            """SELECT sentences.uuid FROM sentences
                JOIN paragraphs ON sentences.paragraph_id=paragraphs.id
                JOIN documents ON paragraphs.doc_hash=documents.hash
                WHERE documents.path=?""",
            (doc.path,),
        ).fetchall()
        expected = sum(len(e.sentences) for e in doc.entries)
        assert len(res) == expected, (
            "Expected number of paragraphs and sentences "
            "in the database to match the number of paragraphs in document"
        )
        return list(map(lambda x: x[0], res))

    def assert_sentences_qdrant(
        self, retriever: SimpleRetriever, uuids: List[str]
    ):
        """
        Asserts that number of sentences in the document matches
        the number of sentences in vector database.

        Parameters
        ----------
        retriever : SimpleRetriever
            Retriever with vector database
        uuids : List[str]
            UUIDs of sentences
        """
        res = retriever.conn.client.retrieve(
            retriever.conn.collection,
            ids=uuids,
        )
        assert len(res) == len(uuids), (
            "Expected number of sentences in the vector database "
            "to match the number of sentences in documents"
        )

    async def assert_document_addition_mocked(
        self, docs: List[Document]
    ) -> Database:
        """
        Sets up mocks for SimpleRetriever, instantiates it, and asserts
        number of calls during addition of the documents.

        Parameters
        ----------
        docs : List[Document]
            Documents to use

        Returns
        -------
        SimpleRetriever
            Used instance
        """
        module_path = "llm_document_analysis.db"
        mock_storage = module_path + ".SqliteStorage"
        mock_ranker = module_path + ".SimpleRetriever"

        with (
            patch(mock_storage),
            patch(mock_ranker),
        ):
            db = Database(":memory")
            db._parse = Mock()
            db.storage.contains_document_hash.return_value = False

            for doc in docs:
                db._parse.return_value = doc
                await db.add_document(
                    DocumentInsertQueryDB(
                        path=doc.path,
                        name="",
                        source_type=doc.source_type,
                        tag="",
                        owner_id="",
                    )
                )

        actual = db._parse.call_count
        assert actual == len(docs), (
            "Expected number of parse actions "
            "to match the number of documents"
        )

        actual = db.storage.add_document.call_count
        assert actual == len(docs), (
            "Expected number of SQLite document additions "
            "to match the number of documents"
        )

        actual = db.retriever.add_embeddings.call_count
        assert actual == len(docs), (
            "Expected number of vector database embedding additions "
            "to match the number of documents"
        )

        return db

    @pytest.mark.xdist_group(name="qdrant")
    @pytest.mark.parametrize(
        "document_batch", ["kenning", "alkali-csd-projects"], indirect=True
    )
    @pytest.mark.parametrize(
        "fraction,repetitions", [(0.1, 5), (0.5, 5), (1.0, 5)]
    )
    async def test_batch_add_remove(
        self, document_batch: List[Document], fraction: float, repetitions: int
    ):
        """
        Tests repetitive additions followed by repetitive removal of documents.
        Verifies whether documents were indeed loaded, unloaded, and if there
        are no residual sentences neither in SQLite database, nor in Qdrant
        database.

        If the documentation for the project is not found, then the test is
        xskipped.

        Parameters
        ----------
        document_batch : List[Document]
            A list of documents to test
        fraction : float
            Fraction of documents to add and then refresh
        repetitions : int
            Number of repetitions
        """
        if not document_batch:
            pytest.skip("Could not find documentation")

        user_id = "test_user"

        db = Database(":memory:")
        db.add_user(user_id)
        db._hash_document = Mock()
        db._parse = Mock()

        document_batch_ids = []
        for doc in document_batch:
            db._hash_document.return_value = self.get_document_hash(doc)
            db._parse.return_value = doc
            doc_id = await db.add_document(
                DocumentInsertQueryDB(
                    path=doc.path,
                    name="",
                    source_type=doc.source_type,
                    tag="",
                    owner_id=user_id,
                )
            )
            document_batch_ids.append((doc_id, doc))

        self.assert_docs_content(db, document_batch)

        n = int(len(document_batch) * fraction)
        for _ in range(repetitions):
            # Select documents
            random.shuffle(document_batch_ids)
            to_remove, other = document_batch_ids[:n], document_batch_ids[n:]

            # Remove
            to_remove_uuids = [
                self.get_db_uuids(db, doc) for _, doc in document_batch_ids
            ]
            for doc_id, _ in to_remove:
                await db.remove_document(doc_id)

            # Check if other are in context
            self.assert_docs_content(db, [doc for _, doc in other])

            # Check if removed
            self.assert_docs_no_content(
                db, [doc for _, doc in to_remove], to_remove_uuids
            )

            # Restore, i.e. add those, that were removed
            for i, (_, doc) in enumerate(to_remove):
                db._hash_document.return_value = self.get_document_hash(doc)
                db._parse.return_value = doc
                doc_id = await db.add_document(
                    DocumentInsertQueryDB(
                        path=doc.path,
                        name="",
                        source_type=doc.source_type,
                        tag="",
                        owner_id=user_id,
                    )
                )
                # Update document ID
                document_batch_ids[i] = (doc_id, doc)

            # Check if everything is back in the context
            self.assert_docs_content(db, document_batch)

        # Remove and verify whether database and context are empty
        for doc_id, _ in document_batch_ids:
            await db.remove_document(doc_id)
        self.assert_empty(db)

    async def test_add(self, temp_documents: List[Document]):
        """
        Tests addition of the document to the database.

        Parameters
        ----------
        documents : List[Document]
            Documents to use
        """
        await self.assert_document_addition_mocked(temp_documents)

    async def test_remove(self, temp_documents: List[Document]):
        """
        Tests removal of the document from the database.

        Parameters
        ----------
        documents : List[Document]
            Documents to use
        """
        db = await self.assert_document_addition_mocked(temp_documents)

        module_path = "llm_document_analysis.db"
        mock_storage = module_path + ".SqliteStorage"
        mock_ranker = module_path + ".SimpleRetriever"

        with (
            patch(mock_storage),
            patch(mock_ranker),
        ):
            for i, _ in enumerate(temp_documents):
                await db.remove_document(i + 1)

        actual = db.retriever.remove_embeddings.call_count
        print(actual)
        assert actual == len(temp_documents), (
            "Expected number of vector database removals "
            "to match the number of documents"
        )

        actual = db.storage.remove_document.call_count
        assert actual == len(temp_documents), (
            "Expected number of vector database document removals"
            "to match the number of documents"
        )

    @pytest.mark.xdist_group(name="qdrant")
    async def test_refresh_valid(self, temp_documents: List[Document]):
        """
        Tests refreshing of the documents in the context.

        Given that the document is present in the database and context,
        it tests whether changes in the database and context after `refresh`
        reflect the addition of the sentence to the document

        Parameters
        ----------
        documents : List[Document]
            Documents to use
        """
        user_id = "test_user"
        chat_id = "test_chat"

        db = Database(":memory:")
        db.add_user(user_id)
        db.add_chat(chat_id, user_id)
        db._parse = Mock()
        db._hash_document = Mock()

        for i, doc in enumerate(temp_documents):
            db._parse.return_value = doc
            db._hash_document.return_value = self.get_document_hash(doc)
            doc_id = await db.add_document(
                DocumentInsertQueryDB(
                    path=doc.path,
                    name="",
                    source_type=doc.source_type,
                    tag="",
                    owner_id=user_id,
                )
            )

            db.add_chat_document(
                ChatDocumentInsertQuery(doc_id, chat_id, user_id, True)
            )

        assert db._parse.call_count == len(temp_documents), (
            "Expected number of parse actions to be equal to the number "
            "of documents"
        )

        for doc in temp_documents:
            uuids = self.assert_sentences_sqlite(db, doc)
            self.assert_sentences_qdrant(db.retriever, uuids)

        # Add a sentence to the first paragraph
        # of the first document
        temp_documents[0].entries[0].sentences.append("Additional sentence")

        for i, doc in enumerate(temp_documents):
            db._parse.return_value = doc
            db._hash_document.return_value = self.get_document_hash(doc)
            with patch(
                "llm_document_analysis.retrieval.storage.sqlite.check_hash"
            ):
                await db.refresh(i + 1)

        for doc in temp_documents:
            uuids = self.assert_sentences_sqlite(db, doc)
            self.assert_sentences_qdrant(db.retriever, uuids)

    @pytest.mark.xdist_group(name="qdrant")
    @pytest.mark.parametrize(
        "document_batch", ["kenning", "alkali-csd-projects"], indirect=True
    )
    @pytest.mark.parametrize("repetitions", [5])
    async def test_batch_refresh_context(
        self, document_batch: List[Document], repetitions: int
    ):
        """
        Tests refreshing of the documents repetitively.

        It splits documents in two parts, sampled and saved, and assigns
        paths of sampled to be paths of saved. Then, sampled documents are
        refreshed, and it is expected them to overwrite contents with their
        content. Then, the process is reversed.

        It is repeated the given number of times.

        If the documentation for the project is not found, then the test is
        xskipped.

        Parameters
        ----------
        document_batch : List[Document]
            A list of documents to test
        repetitions : int
            Number of repetitions
        """
        if not document_batch:
            pytest.skip("Could not find documentation")

        user_id = "test_user"

        db = Database(":memory:")
        db.add_user(user_id)
        db._hash_document = Mock()
        db._parse = Mock()

        # Take even number of documents
        n_half = len(document_batch) // 2
        docs = document_batch[: n_half * 2]
        docs = [(i + 1, doc) for i, doc in enumerate(docs)]

        for _, doc in docs:
            db._hash_document.return_value = self.get_document_hash(doc)
            db._parse.return_value = doc
            await db.add_document(
                DocumentInsertQueryDB(
                    path=doc.path,
                    name="",
                    source_type=doc.source_type,
                    tag="",
                    owner_id=user_id,
                )
            )

        for _ in range(repetitions):
            # Split documents and save paths
            sampled_docs, saved_docs = docs[:n_half], docs[n_half:]
            sampled_ids = [id for id, _ in sampled_docs]

            # Reassign IDs, refresh documents, and expect new context
            for sampled, saved in zip(sampled_docs, saved_docs):
                sampled = (saved[0], sampled[1])
                db._hash_document.return_value = self.get_document_hash(
                    sampled[1]
                )
                db._parse.return_value = sampled[1]
                await db.refresh(sampled[0])
            self.assert_docs_content(db, [doc for _, doc in sampled_docs])

            # Revert changes and expect saved context
            for doc_id, saved in saved_docs:
                db._hash_document.return_value = self.get_document_hash(saved)
                db._parse.return_value = saved
                await db.refresh(doc_id)
            self.assert_docs_content(db, [doc for _, doc in saved_docs])

            # Restore IDs for sampled documents and expect their content
            # still to be present in the context
            for sampled, sampled_id in zip(sampled_docs, sampled_ids):
                sampled = (sampled_id, sampled[1])
            self.assert_docs_content(db, [doc for _, doc in sampled_docs])

        # Remove and verify whether database and context are empty
        for doc_id, _ in docs:
            await db.remove_document(doc_id)
        self.assert_empty(db)

    async def test_refresh_invalid(self, temp_documents: List[Document]):
        """
        Tests refreshing of the documents when the wrong document is passed.

        Given that the document is not present to be in the database,
        asserts that the `ValueError` error is raised when the document
        is passed to the function.

        Parameters
        ----------
        documents : List[Document]
            Documents to use
        """
        module_path = "llm_document_analysis.retrieval"
        mock_encoder = module_path + ".encoders.BGEM3Encoder"
        mock_db = module_path + ".vector.QdrantVectorDB"
        user_id = "test_user"

        with (
            patch(mock_encoder) as mock_encoder,
            patch(mock_db),
        ):
            mock_encoder.return_value.encode.return_value = ([], [])
            db = Database(":memory:")
            db.add_user(user_id)
            db._parse = Mock()
            db.storage.add_document = Mock()
            db.storage.contains_document_hash = Mock()
            db.storage.contains_document_hash.return_value = True

            for i, doc in enumerate(temp_documents[1:], start=1):
                db._parse.return_value = doc
                db.storage.add_document.return_value = i
                await db.add_document(
                    DocumentInsertQueryDB(
                        path=doc.path,
                        name="",
                        source_type=doc.source_type,
                        tag="",
                        owner_id=user_id,
                    )
                )

            with pytest.raises(DocumentNotFoundError):
                await db.refresh(-1)

    async def test_share_document(self, temp_documents: List[Document]):
        """
        Tests granting a user access to a shared document.

        Parameters
        ----------
        documents : List[Document]
            Documents to use
        """
        db = await self.assert_document_addition_mocked(temp_documents)
        db.add_user("test_user")

        module_path = "llm_document_analysis.db"
        mock_storage = module_path + ".SqliteStorage"
        mock_ranker = module_path + ".SimpleRetriever"

        with (
            patch(mock_storage),
            patch(mock_ranker),
        ):
            for i, _ in enumerate(temp_documents):
                db.share_document(i + 1, "test_user")

        actual = db.storage.share_document.call_count
        assert actual == len(temp_documents), (
            "Expected number of SQLite actions "
            "to match the number of documents"
        )

    async def test_get_document_entry(self, temp_documents: List[Document]):
        """
        Tests retrieving document entry.

        Parameters
        ----------
        documents : List[Document]
            Documents to use
        """
        db = await self.assert_document_addition_mocked(temp_documents)

        module_path = "llm_document_analysis.db"
        mock_storage = module_path + ".SqliteStorage"
        mock_ranker = module_path + ".SimpleRetriever"

        with (
            patch(mock_storage),
            patch(mock_ranker),
        ):
            for i, _ in enumerate(temp_documents):
                db.get_document_entry(i + 1)

            actual = db.storage.get_document_entry.call_count
            assert actual == len(temp_documents), (
                "Expected number of SQLite actions "
                "to match the number of documents"
            )
