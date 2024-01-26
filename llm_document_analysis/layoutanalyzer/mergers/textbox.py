# Copyright (c) 2026 Antmicro <www.antmicro.com>
#
# SPDX-License-Identifier: Apache-2.0


"""
Module containing Mergers for TextBoxDetection, ListDetection
and TitleDetection.
"""

from typing import Iterable

from llm_document_analysis.layoutanalyzer.detector.base import Detection
from llm_document_analysis.layoutanalyzer.detector.misc import (
    ListDetection,
    TextBoxDetection,
    TitleDetection,
)
from llm_document_analysis.layoutanalyzer.mergers.base import Element, Merger


class TextBoxElement(Element):
    """Element for TextBoxDetection."""

    ...


class ListElement(Element):
    """Element for ListDetection."""

    ...


class TitleElement(Element):
    """Element for TitleDetection."""

    ...


class TextBoxMerger(Merger):
    """Converts TextBoxDetection into TextBoxElement."""

    inputs = [TextBoxDetection]

    def _merge(
        self, detection: Detection, children: Iterable[Element]
    ) -> Element:
        return TextBoxElement(
            detection=detection,
            text=self._join_children(children),
            content=children,
        )


class TitleMerger(Merger):
    """Converts TitleDetection into TitleElement."""

    inputs = [TitleDetection]

    def _merge(
        self, detection: Detection, children: Iterable[Element]
    ) -> Element:
        return TitleElement(
            detection=detection,
            text=self._join_children(children),
            content=children,
        )


class ListMerger(Merger):
    """Converts ListDetection into ListElement."""

    inputs = [ListDetection]

    def _merge(
        self, detection: Detection, children: Iterable[Element]
    ) -> Element:
        return ListElement(
            detection=detection,
            text=self._join_children(children),
            content=children,
        )


__all__ = [
    "TextBoxElement",
    "ListElement",
    "TitleElement",
    "TextBoxMerger",
    "TitleMerger",
    "ListMerger",
]
