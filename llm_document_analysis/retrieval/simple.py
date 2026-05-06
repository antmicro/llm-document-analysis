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

    def add_payload(self, uuids: Iterable[str], payload: dict[str, list[str]]):
        self.conn.add_payload(uuids, payload)

    def filter(self, results, keywords):
        from rapidfuzz import fuzz

        def match(keyword, threshold=80):
            for x in keywords[keyword]:
                for y in result.payload[keyword]:
                    score = fuzz.partial_ratio(x.lower(), y.lower())
                    if score >= threshold:
                        return True
            return False

        results = results["dense"] + results["sparse"]

        if not keywords or not isinstance(keywords, dict):
            return results
        if "device_name" not in keywords or "manufacturer" not in keywords:
            return results
        if not keywords["device_name"] and not keywords["manufacturer"]:
            return results

        filtered = []
        for result in results:
            if not result.payload:
                continue
            if match("device_name") or match("manufacturer"):
                filtered.append(result)

        if not filtered:
            return results
        return filtered

    def query(
        self,
        storage: Storage,
        text: str,
        limit: int,
        chat_id: ChatId,
        before: int = 3,
        after: int = 3,
        keywords: dict[str, list[str]] = {},
    ) -> tuple[Iterable[SourcedParagraph], Sequence[float], Sequence[int]]:
        import numpy as np

        dense, sparse = self.enc.encode(text)

        requests = [
            Request("dense", dense[0], limit * 3),
            Request("sparse", sparse[0], limit * 3),
        ]

        allowed = storage.get_chat_context(chat_id=chat_id)
        results = self.conn.query(requests, allowed)
        results = self.filter(results, keywords)
        uuids = set([res.uuid for res in results])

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

        paragraph_contents = []
        paragraph_scores = []
        paragraph_ids = []

        for score, (id, paragraph) in paragraphs:
            doc_hash = storage.get_paragraph_document(id)
            components = storage.get_document_components(doc_hash)
            if components:
                paragraph.sentences[0] = (
                    "## "
                    + ", ".join(components)
                    + " "
                    + paragraph.sentences[0]
                )

            paragraph_contents.append(paragraph)
            paragraph_scores.append(score)
            paragraph_ids.append(id)

        return paragraph_contents, paragraph_scores, paragraph_ids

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
