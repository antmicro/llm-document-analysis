# Copyright (c) 2026 Antmicro <www.antmicro.com>
#
# SPDX-License-Identifier: Apache-2.0


"""Module containing classes related to table detectors."""

import statistics
from typing import Iterator

from pdfplumber.table import TableFinder, TableSettings

from llm_document_analysis.layoutanalyzer.detector.base import (
    Detection,
    Detector,
)
from llm_document_analysis.layoutanalyzer.page import (
    BBox,
    Page,
    PDFPlumberPage,
)


class TableDetection(Detection):
    """Table detection."""

    ...


class TableCellDetection(Detection):
    """Table cell detection."""

    ...


class TableRowDetection(Detection):
    """Table row detection."""

    def __init__(self, source_page: Page, bbox: BBox, **kwargs) -> None:
        super().__init__(source_page, bbox, **kwargs)
        self.cells = kwargs["cells"]


class TableCellDetector(Detector):
    """Detector for table cells in tables."""

    inputs = [TableRowDetection]
    outputs = [TableCellDetection]

    def detect(
        self, detection: TableRowDetection
    ) -> Iterator[TableCellDetection]:
        for cell in detection.cells:
            yield TableCellDetection(detection.page, cell)


class PDFPlumberTableRowDetector(Detector):
    """PDFPlumber based detector of table rows."""

    inputs = [TableDetection]
    outputs = [TableRowDetection]
    allowed_pages = [PDFPlumberPage]

    def __init__(
        self, table_settings=None, line_detector: Detector = None
    ) -> None:
        super().__init__()
        self.line_detector = line_detector
        self.table_settings = table_settings if table_settings else {}

    def detect(self, detection: TableDetection) -> Iterator[Detection]:
        page = detection.source_page.crop(detection.bbox.extend(1.05, 1.05))
        char_bboxes = [
            BBox(*map(float, [c["x0"], c["y0"], c["x1"], c["y1"]]))
            for c in page._page.chars
        ]

        if not char_bboxes:
            return

        median_w = statistics.median([c.width for c in char_bboxes])
        median_h = statistics.median([c.height for c in char_bboxes])

        vertical_lines = [detection.bbox.x1, detection.bbox.x2]
        horizontal_lines = [detection.bbox.y1, detection.bbox.y2]

        horizontal_lines.extend(self._get_row_separators(detection))

        table_settings = {
            "explicit_vertical_lines": vertical_lines,
            "explicit_horizontal_lines": horizontal_lines,
            "intersection_x_tolerance": median_w * 2,
            "intersection_y_tolerance": median_h,
            **self.table_settings,
        }

        tf = TableFinder(page._page, TableSettings.resolve(table_settings))
        tables = tf.tables

        tables = sorted(tables, key=lambda x: len(x.cells), reverse=True)

        if not tables:
            return

        rows = tables[0].rows
        brows = []
        for row in rows:
            brow = []
            for cell in row.cells:
                if cell is not None:
                    brow.append(BBox(*cell).int())
            brows.append(brow)

        for row in brows:
            if row:
                yield TableRowDetection(page, BBox.merge(row), cells=row)

    def _get_row_separators(self, detection: Detection):
        if self.line_detector is None:
            return []

        line_detections = self.line_detector(detection, force_children=False)
        bboxes = [det.bbox for det in line_detections]

        seps = []

        for bbox1, bbox2 in zip(bboxes, bboxes[1:]):
            seps.append((bbox1.y2 + bbox2.y1) / 2)

        return seps


__all__ = [
    "TableDetection",
    "TableCellDetection",
    "TableRowDetection",
    "TableCellDetector",
    "PDFPlumberTableRowDetector",
]
