# Copyright (c) 2026 Antmicro <www.antmicro.com>
#
# SPDX-License-Identifier: Apache-2.0


"""Module containing text detectors and detections."""

from typing import Iterator

from llm_document_analysis.layoutanalyzer.detector.base import (
    Detection,
    Detector,
)
from llm_document_analysis.layoutanalyzer.detector.word import (
    LineDetection,
    WordDetection,
)
from llm_document_analysis.layoutanalyzer.page import (
    BBox,
    Page,
    PDFPlumberPage,
)


class TextDetection(Detection):
    """Text detection."""

    def __init__(
        self, source_page: Page, bbox: BBox, text: str, **kwargs
    ) -> None:
        super().__init__(source_page, bbox, **kwargs)
        self.text = text


class PDFPlumberTextDetector(Detector):
    """
    PDFPlumber based text detector.
    It assumes that all words are in the same line.
    """

    inputs = [WordDetection, LineDetection]
    outputs = [TextDetection]
    allowed_pages = [PDFPlumberPage]

    def detect(self, detection: Detection) -> Iterator[Detection]:
        text = detection.page._page.extract_text(y_tolerance=1e9)
        yield TextDetection(detection.page, detection.bbox, text)


__all__ = ["TextDetection", "PDFPlumberTextDetector"]
