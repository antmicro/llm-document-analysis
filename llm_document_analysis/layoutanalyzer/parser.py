# Copyright (c) 2026 Antmicro <www.antmicro.com>
#
# SPDX-License-Identifier: Apache-2.0


"""Module containing the parser."""

from llm_document_analysis.layoutanalyzer.detector.any import RootDetection
from llm_document_analysis.layoutanalyzer.detector.base import Detector
from llm_document_analysis.layoutanalyzer.page import BBox, Page


class Parser:
    """Parser capable of converting pages into detection trees."""

    def __init__(self, root_detector: Detector) -> None:
        self.root_detector = root_detector

    def parse(self, page: Page):
        root = RootDetection(page, BBox(0, 0, page.width, page.height))

        self.root_detector(root)

        return root


__all__ = [
    "Parser",
]
