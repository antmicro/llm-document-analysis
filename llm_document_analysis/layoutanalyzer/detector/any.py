# Copyright (c) 2026 Antmicro <www.antmicro.com>
#
# SPDX-License-Identifier: Apache-2.0


"""Module containing classes related to root detectors."""

from typing import Iterator

import numpy as np

from llm_document_analysis.layoutanalyzer.detector.base import (
    Detection,
    Detector,
)
from llm_document_analysis.layoutanalyzer.detector.misc import (
    FigureDetection,
    ListDetection,
    TextBoxDetection,
    TitleDetection,
)
from llm_document_analysis.layoutanalyzer.detector.table import TableDetection
from llm_document_analysis.layoutanalyzer.page import BBox, Page


class RootDetection(Detection):
    """Root detection."""

    ...


class DiTDetector(Detector):
    """DiT based root detector."""

    inputs = [RootDetection]
    outputs = [
        TableDetection,
        TitleDetection,
        ListDetection,
        TextBoxDetection,
        FigureDetection,
    ]

    def __init__(
        self,
        config_file=None,
        weights_file=None,
        score_threshold=0.6,
        postprocessors=None,
        detection_map=None,
        batch_size=1,
        resolution=100,
    ) -> None:
        super().__init__(postprocessors=postprocessors)

        self.score_threshold = score_threshold
        self.resolution = resolution

        from llm_document_analysis.layoutanalyzer.models.dit.model import (
            DiTModel,
        )

        self._model = DiTModel(
            batch_size=batch_size,
            config_file=config_file,
            weights_file=weights_file,
        )

        self.detection_map = detection_map
        if self.detection_map is None:
            self.detection_map = {
                0: TextBoxDetection,
                1: TitleDetection,
                2: ListDetection,
                3: TableDetection,
                4: FigureDetection,
            }

    def detect(self, detection: Detection) -> Iterator[Detection]:
        page = detection.page
        page_im = page.to_img(resolution=self.resolution)
        layout = next(iter(self._model.analyze([page_im])))

        for e in layout:
            if e.score < self.score_threshold:
                continue

            if (det := self.detection_map.get(e.pred, None)) is not None:
                bbox = self._convert_bbox(page_im, page, e.bbox)
                yield det(page, bbox, e.score)

    def _convert_bbox(self, im: np.ndarray, page: Page, bbox: BBox) -> BBox:
        return bbox.scale(
            page.width / im.shape[1],
            page.height / im.shape[0],
        ).int()


__all__ = [
    "RootDetection",
    "DiTDetector",
]
