# Copyright (c) 2026 Antmicro <www.antmicro.com>
#
# SPDX-License-Identifier: Apache-2.0


"""Module containing detectors and detections for words and their clusters."""

from typing import Iterator

from llm_document_analysis.layoutanalyzer.detector.base import (
    Detection,
    Detector,
)
from llm_document_analysis.layoutanalyzer.page import BBox, PDFPlumberPage


class LineDetection(Detection):
    """Text line detection."""

    ...


class WordDetection(Detection):
    """Word detection."""

    ...


class PDFPlumberLineDetector(Detector):
    """
    PDFPlumber based line detector.
    Vertically overlapping lines are merged,
    which makes it inappropriate for multi-column pages.
    """

    inputs = Detection.types
    outputs = [LineDetection]
    allowed_pages = [PDFPlumberPage]

    def __init__(self, line_settings=None, merge_threshold=0.1) -> None:
        super().__init__()
        self.line_settings = line_settings if line_settings else {}
        self.merge_threshold = merge_threshold

    def detect(self, detection: Detection) -> Iterator[Detection]:
        lines = detection.page._page.extract_text_lines()
        line_bboxes = {
            BBox(line["x0"], line["top"], line["x1"], line["bottom"])
            for line in lines
        }
        merged_line_bboxes = set()

        while line_bboxes:
            bbox = line_bboxes.pop()
            to_merge = {bbox}
            for b in line_bboxes:
                if b.proj_y.ioa(bbox.proj_y) >= self.merge_threshold:
                    to_merge.add(b)

            if to_merge:
                merged_line_bboxes.add(BBox.merge(to_merge))
            line_bboxes.difference_update(to_merge)

        sorted_line_bboxes = list(
            sorted(merged_line_bboxes, key=lambda x: x.center[1])
        )

        for bbox in sorted_line_bboxes:
            yield LineDetection(detection.page, bbox)


class PDFPlumberWordDetector(Detector):
    """
    PDFPlumber based word detector.
    """

    inputs = Detection.types
    outputs = [WordDetection]
    allowed_pages = [PDFPlumberPage]

    def __init__(self, word_settings=None) -> None:
        super().__init__()
        self.word_settings = word_settings if word_settings else {}

    def detect(self, detection: Detection) -> Iterator[Detection]:
        for word in detection.page._page.extract_words(**self.word_settings):
            yield WordDetection(
                detection.page,
                BBox(
                    word["x0"],
                    word["top"],
                    word["x1"],
                    word["bottom"],
                ),
            )  # TODO: adjacent word merging should be implemented (if it is necessary) # noqa: E501


__all__ = [
    "LineDetection",
    "WordDetection",
    "PDFPlumberLineDetector",
    "PDFPlumberWordDetector",
]
