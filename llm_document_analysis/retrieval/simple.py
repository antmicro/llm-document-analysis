# Copyright (c) 2026 Antmicro <www.antmicro.com>
#
# SPDX-License-Identifier: Apache-2.0


"""
Module containing a simple retriever.
"""

from itertools import chain
from typing import Iterable, Optional, Sequence

from llm_document_analysis.config import Config
from llm_document_analysis.extract.formats import (
    Document,
    SourcedParagraph,
)
from llm_document_analysis.retrieval.base import Retriever
from llm_document_analysis.retrieval.encoders.bgem3 import BGEM3Encoder
from llm_document_analysis.retrieval.rerankers.crossencoder import (
    CrossEncoderReranker,
)
from llm_document_analysis.retrieval.storage.base import Storage
from llm_document_analysis.retrieval.storage.entry import ChatId
from llm_document_analysis.retrieval.vector.base import (
    Entry,
    NewEntry,
    Request,
)
from llm_document_analysis.retrieval.vector.qdrant import QdrantVectorDB
from llm_document_analysis.retrieval.vector.types import (
    DenseVecKind,
    SparseVecKind,
)
from llm_document_analysis.utils.logger import Logger


class SimpleRetriever(Retriever):
    """
    Retriever using both sparse and dense encodings from BGE-M3 encoder.
    The results are sorted using the CrossEncoder reranker.
    """

    def __init__(
        self,
        location: str,
        sentence: bool = False,
        same_paragraph: bool = True,
        config: Optional[Config] = None,
    ) -> None:
        """
        Create SimpleRetriever instance.

        Parameters
        ----------
        location : str
            Location of the database
        sentence : bool
            Whether to retrieve single sentences rather than paragraphs
        same_paragraph : bool
            Whether retrieved sentences have to belong to the same paragraph
        config : Optional[Config]
            Configuration.
        """
        super().__init__(location, sentence, same_paragraph)

        if config is None:
            config = Config({})

        self.conn = QdrantVectorDB(
            [
                DenseVecKind("dense", 1024, DenseVecKind.Distance.DOT),
                SparseVecKind("sparse"),
            ],
            "paragraphs",
            location,
        )

        bge_m3_params = {
            "disable_logging": Logger.should_disable_third_party_logging()
        }
        bge_m3_params |= config.get(BGEM3Encoder)
        self.enc = BGEM3Encoder(**bge_m3_params)
        self.rank = CrossEncoderReranker(**config.get(CrossEncoderReranker))

        self.config = config

    def load(self):
        self.enc.load()
        self.rank.load()

    def unload(self):
        self.enc.unload()
        self.rank.unload()

    def add_embeddings(self, doc: Document, uuids: Iterable[str]):
        formatted = list(
            chain(*[[s for s in par.sentences] for par in doc.entries])
        )
        dense, sparse = self.enc.encode(formatted)

        new_entries = [
            NewEntry(uuid=id, vecs=[d, s])
            for id, d, s in zip(uuids, dense, sparse)
        ]

        self.conn.add(new_entries)

    def add_preamble_embeddings(self, preamble: str, uuids: Iterable[str]):
        dense, sparse = self.enc.encode([preamble])

        new_entries = [
            NewEntry(uuid=id, vecs=[d, s])
            for id, d, s in zip(uuids, dense, sparse)
        ]

        self.conn.add(new_entries)

    def query(
        self,
        storage: Storage,
        text: str,
        limit: int,
        chat_id: ChatId,
        before: int = 3,
        after: int = 3,
    ) -> tuple[Iterable[SourcedParagraph], Sequence[float], Sequence[int]]:
        import numpy as np

        dense, sparse = self.enc.encode(text)

        requests = [
            Request("dense", dense[0], limit * 3),
            Request("sparse", sparse[0], limit * 3),
        ]

        allowed = storage.get_chat_context(chat_id=chat_id)
        results = self.conn.query(requests, allowed)

        uuids = set([res.uuid for res in chain(*results.values())])

        # Retrieve paragraphs using the specified method
        if self.sentence and self.same_paragraph:
            paragraphs = storage.get_chat_unique_sentences_from_paragraph(
                sentence_ids=uuids, chat_id=chat_id, before=before, after=after
            )
        elif self.sentence:
            paragraphs = storage.get_chat_unique_sentences(
                sentence_ids=uuids, chat_id=chat_id, before=before, after=after
            )
        else:
            paragraphs = storage.get_chat_unique_paragraphs(
                sentence_ids=uuids, chat_id=chat_id
            )

        # Order paragraphs based on scores
        scores = self.rank.score(
            [(text, paragraph.format()) for _, paragraph in paragraphs]
        )
        if scores.tolist():
            # Calculate softmax
            scores = np.exp(scores) / np.sum(np.exp(scores))

        paragraphs = [
            x for x in sorted(zip(scores, paragraphs), key=lambda x: -x[0])
        ][:limit]

        # Retrieve a preamble for each paragraph
        documents = [
            storage.get_paragraph_document(paragraph[1][0])
            for paragraph in paragraphs
        ]

        preambles = []
        for document in documents:
            preamble = storage.get_preamble_paragraph(
                document, chat_id=chat_id
            )
            if preamble and preamble not in preambles:
                preambles.append(preamble)

        scores = self.rank.score(
            [(text, paragraph.format()) for _, paragraph in preambles]
        )
        if scores.tolist():
            scores = np.exp(scores) / np.sum(np.exp(scores))

        preambles = [par for par in zip(scores, preambles)]

        # Order paragraphs based on the document they belong to
        new_paragraphs = []
        for score, (preamble_id, preamble) in preambles:
            sentences = list(preamble.sentences)
            sentences.insert(
                0, "The paragraphs below are taken from one document. "
            )
            preamble.sentences = sentences
            new_paragraphs.append((score, (preamble_id, preamble)))

            document_paragraphs = [
                paragraph
                for paragraph in paragraphs
                if paragraph[1][1].source == preamble.source
            ]

            new_paragraphs.extend(
                [
                    (score, (par_id, paragraph))
                    for score, (par_id, paragraph) in document_paragraphs
                    if par_id != preamble_id
                ]
            )

        sources = [preamble[1][1].source for preamble in preambles]
        new_paragraphs.extend(
            [
                paragraph
                for paragraph in paragraphs
                if paragraph[1][1].source not in sources
            ]
        )

        paragraph_content = [par for _, (_, par) in new_paragraphs]
        paragraph_scores = [score for score, (_, _) in new_paragraphs]
        paragraph_ids = [id for _, (id, _) in new_paragraphs]

        return paragraph_content, paragraph_scores, paragraph_ids

    def score_response(
        self, paragraphs: Iterable[SourcedParagraph], text: str
    ) -> Sequence[float]:
        import numpy as np

        scores = self.rank.score([(text, p.format()) for p in paragraphs])
        if scores.tolist():
            # Calculate softmax
            scores = np.exp(scores) / np.sum(np.exp(scores))
        return scores

    def remove_embeddings(self, uuids: Iterable[str]):
        entries = [Entry(uuid=id) for id in uuids]
        self.conn.remove(entries)
