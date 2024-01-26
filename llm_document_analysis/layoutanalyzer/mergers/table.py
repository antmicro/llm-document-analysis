# Copyright (c) 2026 Antmicro <www.antmicro.com>
#
# SPDX-License-Identifier: Apache-2.0


"""
Module containing Mergers for TableDetection,TableRowDetection
and TableCellDetection.
"""

from itertools import chain, zip_longest
from typing import Iterable

from llm_document_analysis.layoutanalyzer.detector.base import Detection
from llm_document_analysis.layoutanalyzer.detector.table import (
    TableCellDetection,
    TableDetection,
    TableRowDetection,
)
from llm_document_analysis.layoutanalyzer.mergers.base import Element, Merger


class TableCellElement(Element):
    """Element for TableCellDetection."""

    ...


class TableRowElement(Element):
    """Element for TableRowDetection."""

    ...


class TableElement(Element):
    """Element for TableDetection."""

    ...


class TableCellMerger(Merger):
    """Converts TableCellDetection into TableCellElement."""

    inputs = [TableCellDetection]

    def _merge(
        self, detection: Detection, children: Iterable[Element]
    ) -> Element:
        text = "\n".join([child.text for child in children])
        return TableCellElement(detection, text, children)


class TableRowMerger(Merger):
    """Converts TableRowDetection into TableRowElement."""

    inputs = [TableRowDetection]

    def _merge(
        self, detection: Detection, children: Iterable[Element]
    ) -> Element:
        return TableRowElement(
            detection=detection,
            text=self._join_children(children, " | "),
            content=children,
        )


class TableMerger(Merger):
    """Converts TableDetection into TableElement."""

    inputs = [TableDetection]

    def _merge(
        self, detection: Detection, children: Iterable[Element]
    ) -> Element:
        if not children:
            return TableElement(detection=detection, text="", content=children)

        padded_rows = self._pad_rows(children)
        str_rows = self._to_str_rows(padded_rows)
        text = self._create_markdown_table(str_rows)

        return TableElement(detection=detection, text=text, content=children)

    @classmethod
    def _pad_rows(cls, rows):
        col_n = max([len(row.content) for row in rows])

        padded_rows = []

        for row in rows:
            padded_rows.append(
                row.content + (col_n - len(row.content)) * [None]
            )

        return padded_rows

    @classmethod
    def _to_str_rows(cls, rows):
        str_rows = []
        for row in rows:
            str_row = []
            for cell in row:
                if cell is None:
                    str_row.append("")
                else:
                    str_row.append(cell.text)
            str_rows.append(str_row)

        return str_rows

    @classmethod
    def _create_markdown_table(cls, rows):
        col_lens = cls._get_column_lengths(rows)
        lines = ["-|-".join(["-" * len for len in col_lens])]
        for row in rows:
            for rowline in zip_longest(
                *map(str.splitlines, row), fillvalue=""
            ):
                new_row = []
                for length, cell in zip(col_lens, rowline):
                    new_row.append(cell.ljust(length))

                lines.append(" | ".join(new_row))

            lines.append("-|-".join(["-" * len for len in col_lens]))

        text = "\n".join([f"|{line}|" for line in lines])
        return text

    @classmethod
    def _get_column_lengths(cls, str_rows):
        lengths = []
        for col in chain(zip(*str_rows)):
            length = 0
            for cell in col:
                lines = cell.splitlines()
                if not lines:
                    continue

                ml = max(map(len, lines))
                length = max(length, ml)
            lengths.append(length)
        return lengths


__all__ = [
    "TableCellElement",
    "TableRowElement",
    "TableElement",
    "TableCellMerger",
    "TableRowMerger",
    "TableMerger",
]
