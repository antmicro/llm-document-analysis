# Copyright (c) 2026 Antmicro <www.antmicro.com>
#
# SPDX-License-Identifier: Apache-2.0


"""
Module for testing `qdrant.py`.
"""

from itertools import chain
from typing import List
from uuid import uuid4

import pytest

from llm_document_analysis.extract.formats import Document
from llm_document_analysis.retrieval.encoders.bgem3 import BGEM3Encoder
from llm_document_analysis.retrieval.vector.base import NewEntry
from llm_document_analysis.retrieval.vector.qdrant import QdrantVectorDB
from llm_document_analysis.retrieval.vector.types import (
    DenseVecKind,
    SparseVecKind,
)


class TestQdrantVectorDB:
    """Class for testing `QdrantVectorDB."""

    def setup_method(self, method):
        """Creates instance and initializes `BGEM3Encoder`."""
        self.collection_name = "paragraphs"
        self.enc = BGEM3Encoder()
        self.conn = QdrantVectorDB(
            [
                DenseVecKind("dense", 1024, DenseVecKind.Distance.DOT),
                SparseVecKind("sparse"),
            ],
            self.collection_name,
            ":memory:",
        )

    def get_entries(self, docs: List[Document]) -> List[List[NewEntry]]:
        """
        For each document, returns a list of entries ready to be inserted.

        Formats sentences and encodes them to dense and sparse vectors,
        which are used to create `NewEntry`.

        Parameters
        ----------
        docs : List[Document]
            List of documents to process

        Returns
        -------
        List[List[NewEntry]]
            List of collections of entries corresponding to the documents
        """
        docs_entries = []
        for doc in docs:
            all_sentence_ids = []
            formatted = []
            for paragraph in doc.entries:
                sentence_ids = [str(uuid4()) for _ in paragraph.sentences]
                for s, s_id in zip(paragraph.sentences, sentence_ids):
                    formatted.append(s)
                    all_sentence_ids.append(s_id)

            dense, sparse = self.enc.encode(formatted)

            docs_entries.append(
                [
                    NewEntry(uuid=id, vecs=[d, s])
                    for id, d, s in zip(all_sentence_ids, dense, sparse)
                ]
            )

        return docs_entries

    @pytest.mark.xdist_group(name="qdrant")
    def test_add_multiple_documents(self, documents: List[Document]):
        """
        Tests removal of all points.

        Adds multiple documents to the database
        and verifies whether the amount of sentences matches the
        the number of points associated with the document.

        Parameters
        ----------
        documents : List[Document]
            Documents to use
        """
        docs_entries = self.get_entries(documents)

        docs_uuids = []
        for entries in docs_entries:
            uuids = [e.uuid for e in entries]
            docs_uuids.append(uuids)
            self.conn.add(entries)

        for sentence_ids, doc in zip(docs_uuids, documents):
            points = self.conn.client.retrieve(
                collection_name=self.collection_name, ids=sentence_ids
            )
            assert len(points) == len(sentence_ids), (
                "Expected number of points to match the "
                + f"number of sentences + {len(sentence_ids)}"
            )

    @pytest.mark.xdist_group(name="qdrant")
    def test_remove_multiple_documents(self, documents: List[Document]):
        """
        Tests removal of a subset of points.

        Similarly to the `test_add_multiple_documents`, it checks
        whether documents were added properly, but then it tests
        whether the first document is deleted: no sentences of the
        document should be present in the database.

        Parameters
        ----------
        documents : List[Document]
            Documents to use
        """
        docs_entries = self.get_entries(documents)

        docs_uuids = []
        for entries in docs_entries:
            uuids = [e.uuid for e in entries]
            docs_uuids.append(uuids)
            self.conn.add(entries)

        for sentence_ids, doc in zip(docs_uuids, documents):
            points = self.conn.client.retrieve(
                collection_name=self.collection_name, ids=sentence_ids
            )
            assert len(points) == len(sentence_ids), (
                "Expected number of points to match "
                + f"the number of sentences: {len(sentence_ids)}"
            )

        self.conn.remove(docs_entries[0])
        points = self.conn.client.retrieve(
            collection_name=self.collection_name, ids=docs_uuids[0]
        )
        assert len(points) == 0, "Expected data of the document to be absent"

        for uuids, entries in zip(docs_uuids[1:], docs_entries[1:]):
            points = self.conn.client.retrieve(
                collection_name=self.collection_name, ids=uuids
            )
            assert len(points) == len(
                uuids
            ), "Expected documents to stay without changes"

    @pytest.mark.xdist_group(name="qdrant")
    def test_get_all_points(self, documents: List[Document]):
        """
        Tests retrieval of all points.

        Adds points into the database and retrieve them.
        Compares whether the UUIDs match.

        Parameters
        ----------
        documents : List[Document]
            Documents to use
        """
        entries = list(chain(*self.get_entries(documents)))
        self.conn.add(entries)
        retrieved_records = self.conn.get_points(entries)

        initial_uuids = [e.uuid for e in entries]
        retrieved_uuids = [record.id for record in retrieved_records]

        assert frozenset(initial_uuids) == frozenset(
            retrieved_uuids
        ), "Expected retrieved points to have the same UUIDs"

    @pytest.mark.xdist_group(name="qdrant")
    def test_get_some_points(self, documents: List[Document]):
        """
        Tests retrieval of a subset of points.

        Adds points into the database and retrieve some of them.
        Compares whether the UUIDs match of a specific document.

        Parameters
        ----------
        documents : List[Document]
            Documents to use
        """
        entries = self.get_entries(documents)
        entries_to_check = entries[0]
        all_entries = list(chain(*entries))
        self.conn.add(all_entries)
        retrieved_records = self.conn.get_points(entries_to_check)

        initial_uuids = [e.uuid for e in entries_to_check]
        retrieved_uuids = [record.id for record in retrieved_records]

        assert frozenset(initial_uuids) == frozenset(
            retrieved_uuids
        ), "Expected retrieved points to have the same UUIDs"
