# Copyright (c) 2026 Antmicro <www.antmicro.com>
#
# SPDX-License-Identifier: Apache-2.0


"""
Module with abstract class definition for paragraph retrieval.
"""

from abc import ABC, abstractmethod
from typing import Iterable, Sequence

from llm_document_analysis.config import Configurable
from llm_document_analysis.extract.formats import (
    Document,
    SourcedParagraph,
)
from llm_document_analysis.retrieval.storage.base import Storage
from llm_document_analysis.retrieval.storage.entry import ChatId


class Retriever(Configurable, ABC):
    """
    Abstract class representing document retriever.
    """

    def __init__(
        self,
        location: str = "db",
        sentence: bool = False,
        same_paragraph: bool = True,
    ) -> None:
        self.location = location
        self.sentence = sentence
        self.same_paragraph = same_paragraph

    @abstractmethod
    def load(self):
        """Loads the models."""
        ...

    @abstractmethod
    def unload(self):
        """Unloads the models."""
        ...

    @abstractmethod
    def add_embeddings(self, doc: Document, uuids: Iterable[str]):
        """
        Calculates embeddings and adds them to the vector database.

        Parameters
        ----------
        doc : Document
            Document to add
        uuids : Iterable[str]
            UUIDs of sentences
        """
        ...

    @abstractmethod
    def add_preamble_embeddings(self, preamble: str, uuids: Iterable[str]):
        """
        Calculates embeddings for the document preamble
        and adds them to the vector database.

        Parameters
        ----------
        preamble : str
            Preamble text to encode
        uuids : Iterable[str]
            UUIDs of sentences
        """
        ...

    @abstractmethod
    def query(
        self,
        storage: Storage,
        text: str,
        limit: int,
        chat_id: ChatId,
        before: int = 3,
        after: int = 3,
    ) -> tuple[Iterable[SourcedParagraph], Sequence[float], Sequence[int]]:
        """
        Looks up relevant paragraphs for the given text.

        Parameters
        ----------
        storage: Storage
            Object for document lookup
        text : str
            Text used for search
            database.
        limit : int
            Number of relevant paragraphs to fetch
        chat_id : ChatId
            Chat ID
        before : int
            Number of sentences before the selected one to fetch
        after : int
            Number of sentences after the selected one to fetch

        Returns
        -------
        tuple[Iterable[SourcedParagraph], Sequence[float], Sequence[int]]
            Sorted list of paragraphs by their proximity to the query,
            their scores and database IDs
        """
        ...

    @abstractmethod
    def remove_embeddings(self, uuids: Iterable[str]):
        """
        Removes sentences, headings and paragraphs from the
        database and deletes corresponding entries in the
        vector database.

        Parameters
        ----------
        uuids : Iterable[str]
            UUIDs of sentences
        """
        ...

    @abstractmethod
    def score_response(
        self, paragraphs: Iterable[SourcedParagraph], text: str
    ) -> Sequence[float]:
        """
        Ranks paragraphs relevance for a given text and applies
        softmax on the results.

        Parameters
        ----------
        paragraphs : Iterable[SourcedParagraph]
            Paragraphs to score
        text : str
            Text for scoring

        Returns
        -------
        Sequence[float]
            Paragraph scores
        """
        ...
