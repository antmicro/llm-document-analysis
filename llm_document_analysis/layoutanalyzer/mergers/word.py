# Copyright (c) 2026 Antmicro <www.antmicro.com>
#
# SPDX-License-Identifier: Apache-2.0


"""Module containing Mergers for LineDetection and WordDetection."""

from typing import Iterable

from llm_document_analysis.layoutanalyzer.detector.base import Detection
from llm_document_analysis.layoutanalyzer.detector.word import (
    LineDetection,
    WordDetection,
)
from llm_document_analysis.layoutanalyzer.mergers.base import Element, Merger


class LineElement(Element):
    """Element for LineDetection."""

    ...


class WordElement(Element):
    """Element for WordDetection."""

    ...


class LineMerger(Merger):
    """Converts LineDetection into LineElement."""

    inputs = [LineDetection]
    leaf = True

    def _merge(self, detection: Detection, _: Iterable[Element]) -> Element:
        text = "".join([child.text for child in detection])
        return LineElement(detection, text)


class WordMerger(Merger):
    """Converts WordDetection into WordElement."""

    inputs = [WordDetection]
    leaf = True

    def _merge(self, detection: Detection, _: Iterable[Element]) -> Element:
        text = "".join([child.text for child in detection])
        return WordElement(detection, text)


__all__ = [
    "LineElement",
    "WordElement",
    "LineMerger",
    "WordMerger",
]
