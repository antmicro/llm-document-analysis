# Copyright (c) 2026 Antmicro <www.antmicro.com>
#
# SPDX-License-Identifier: Apache-2.0


"""
Module with chat history storage.
"""

from dataclasses import dataclass
from typing import Iterator, List, Optional, Union

from rich.text import Text

from llm_document_analysis.extract.formats import SourcedParagraph


@dataclass
class RankedParagraph(SourcedParagraph):
    """Paragraph with calculated with respect to the query and to response."""

    query_score: float
    response_score: float

    @classmethod
    def from_sourced(
        cls,
        paragraph: SourcedParagraph,
        query_score: float,
        response_score: float,
    ) -> "RankedParagraph":
        return cls(
            source=paragraph.source,
            filename=paragraph.filename,
            headings=paragraph.headings,
            sentences=paragraph.sentences,
            query_score=query_score,
            response_score=response_score,
        )

    def to_dict(self):
        return {
            "headings": self.headings,
            "sentences": self.sentences,
            "source": self.source,
            "filename": self.filename,
            "query_score": float(self.query_score),
            "response_score": float(self.response_score),
        }


@dataclass
class HistoryEntry:
    """
    Object representing one history entry.

    Attributes
    ----------
    response : str
        Answer to the given question
    reasoning : Optional[str]
        Analysis performed by the model when answering the question
    prompt : Optional[str]
        Question asked by the user (not full prompt passed to the model)
    full_prompt : Optional[str]
        Full prompt passed to the model
    context : Optional[List[str]]
        Additional information received from database based on the prompt
    paragraphs : Optional[List[SourcedParagraphs]]
        List of relevant paragraphs
    retrieval_time : Optional[float]
        Time it took to retrieve relevant paragraphs
    llm_processing_time : Optional[float]
        Time it took to generate the LLM response
    total_time : Optional[float]
        Total time it took to process the query
    """

    response: Union[str, Text]
    reasoning: Optional[str] = None
    prompt: Optional[str] = None
    full_prompt: Optional[str] = None
    context: Optional[List[str]] = None
    paragraphs: Optional[List[SourcedParagraph]] = None
    retrieval_time: Optional[float] = None
    llm_processing_time: Optional[float] = None
    total_time: Optional[float] = None

    def format_str(self) -> str:
        text = str(self.response)
        if not self.paragraphs:
            return text

        text += "\n\n"

        return text

    def format_console(self, response=True) -> Text:
        if response:
            text = self.response
            if not isinstance(text, Text):
                text = Text(self.response)
        else:
            text = Text("")

        if not self.paragraphs:
            return text

        text.append("\n---\n\n")
        text.append("More information can be found in:")
        for i, par in enumerate(self.paragraphs):
            text.append(f"\n {i + 1}. ")
            text.append(par.source.replace("[", "\\["), style="purple")
            if isinstance(par, RankedParagraph):
                q_score = round(par.query_score * 100, 2)
                r_score = round(par.response_score * 100, 2)
                text.append(
                    f"* **query relation: {q_score}%** \n", style="green"
                )
                text.append(
                    f"* **response relation: {r_score}%**", style="blue"
                )
            text.append(" ")
            text.append(" > ".join(par.headings).replace("[", "\\["))
        text.append("\n\n---")

        return text


class HistoryIter(Iterator[HistoryEntry]):
    """
    Iterator over History.

    Goes from the oldest to the newest entries.
    """

    def __init__(self, history: List[HistoryEntry]):
        """
        Creates new iterator.

        Parameters
        ----------
        history : List[HistoryEntry]
            List with history entries
        """
        super().__init__()
        self._history = history
        self.iter = iter(self._history)

    def __next__(self):
        """Returns next, newer entry in history."""
        return next(self.iter)

    def __bool__(self) -> bool:
        """Returns True if the the history is not empty."""
        return len(self._history) > 0


class History:
    """
    Representation of chat history.
    """

    def __init__(self):
        self._history: List[HistoryEntry] = []

    def add_entry(self, history_entry: HistoryEntry):
        """
        Adds new entry to the history.

        Parameters
        ----------
        history_entry : HistoryEntry
            History entry to add
        """
        self._history.append(history_entry)

    def forget(self):
        """
        Removes all history entries.
        """
        self._history = []

    def last(self) -> Optional[HistoryEntry]:
        """
        Get last history entry.

        Returns
        -------
        Optional[HistoryEntry]
            Last history entry
        """
        if self._history:
            return self._history[-1]
        return None

    def __iter__(self):
        """Returns HistoryIter iterating over the given history."""
        return HistoryIter(self._history[:])

    def __len__(self):
        """Returns length of the history."""
        return len(self._history)
