# Copyright (c) 2026 Antmicro <www.antmicro.com>
#
# SPDX-License-Identifier: Apache-2.0


"""
Module for parsing table dataset entries.
"""

from dataclasses import dataclass
from typing import Any, Dict, Iterator, List, Tuple, Union

from llm_document_analysis.extract.formats import Table
from llm_document_analysis.retrieval.storage.entry import DocId
from llm_document_analysis.utils.dataset.strategies import (
    DatasetEntry,
    Strategy,
)


@dataclass
class TableEntry:
    """Class representing a table entry in the dataset."""

    name: str
    description: str
    table: Table
    doc_id: DocId | None = None


@dataclass
class TableQuestionAnswer(DatasetEntry):
    """
    Dataset entry for question, answer, table, which contains the answer at
    the stored coordinates.
    """

    table: TableEntry
    question: str
    answer: str
    coordinate: Tuple[int, int]


class TableExtraction(Strategy):
    """
    Apart from question and answer, extracts tables from the dataset.
    """

    def __call__(
        self, content: Union[Dict[str, Any], List[Any]]
    ) -> Iterator[DatasetEntry]:
        for item in content:
            # Add table
            table = item["table"]
            table = TableEntry(
                name=table["name"],
                description=table["description"],
                table=Table.from_source(
                    content=table["content"],
                    table_format=Table.Format.CSV,
                    table_parser_config={
                        "header": table.get("header") or "infer",
                        "delimiter": ";",
                    },
                ),
            )

            # Add questions for the table
            questions = item["questions"]
            for question in questions:
                yield TableQuestionAnswer(
                    table=table,
                    question=question["question"],
                    answer=question["answer"],
                    coordinate=(question["row"], question["col"]),
                )
