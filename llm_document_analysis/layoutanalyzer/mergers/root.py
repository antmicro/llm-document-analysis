# Copyright (c) 2026 Antmicro <www.antmicro.com>
#
# SPDX-License-Identifier: Apache-2.0


"""Module containing Merger for RootDetection."""

from typing import Iterable

from llm_document_analysis.layoutanalyzer.detector.any import RootDetection
from llm_document_analysis.layoutanalyzer.detector.base import Detection
from llm_document_analysis.layoutanalyzer.mergers.base import Element, Merger


class RootElement(Element):
    """Element for RootDetection."""

    ...


class RootMerger(Merger):
    """Converts RootDetection into RootElement."""

    inputs = [RootDetection]

    def _merge(
        self, detection: Detection, children: Iterable[Element]
    ) -> Element:
        return RootElement(
            detection=detection,
            text=self._join_children(children, sep="\n\n"),
            content=children,
        )


__all__ = [
    "RootElement",
    "RootMerger",
]
