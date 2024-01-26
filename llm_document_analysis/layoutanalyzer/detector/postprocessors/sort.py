# Copyright (c) 2026 Antmicro <www.antmicro.com>
#
# SPDX-License-Identifier: Apache-2.0


"""Module containing postprocessors used for sorting."""

from itertools import chain
from typing import TYPE_CHECKING, Iterable

from llm_document_analysis.layoutanalyzer.detector.postprocessors.base import (
    Postprocessor,
)
from llm_document_analysis.layoutanalyzer.page import BBox

if TYPE_CHECKING:
    from llm_document_analysis.layoutanalyzer.detector.base import Detection


class ColumnSorter(Postprocessor):
    """Two column detection sorter."""

    def __init__(self, N=100, q=3) -> None:
        super().__init__()
        self.N = N
        self.q = q

    def process(
        self, detections: "Iterable[Detection]"
    ) -> "Iterable[Detection]":
        if not detections:
            return []

        center_x = self._find_center(detections)

        column_dets, central_dets = self._to_column_and_central(
            center_x, detections
        )
        split_dets = self._split_column(column_dets, central_dets)

        split_dets = [
            self._sort_columns(center_x, dets) for dets in split_dets
        ]
        return self._merge_column_central(split_dets, central_dets)

    def _sort_columns(
        self, center_x: float, column: "Iterable[Detection]"
    ) -> "Iterable[Detection]":
        def key_func(det: "Detection"):
            x, y = det.bbox.center
            return x > center_x, y

        return list(sorted(column, key=key_func))

    def _merge_column_central(
        self,
        split_dets: "Iterable[Iterable[Detection]]",
        central_dets: "Iterable[Detection]",
    ) -> "Iterable[Detection]":
        from llm_document_analysis.layoutanalyzer.detector.base import (
            Detection,
        )

        def key_func(x):
            if not isinstance(x, Detection):
                return BBox.merge([det.bbox for det in x]).center[-1]

            return x.bbox.center[-1]

        merged = list(sorted(chain(split_dets, central_dets), key=key_func))
        flattened = []
        for x in merged:
            if not isinstance(x, Detection):
                flattened.extend(x)
            else:
                flattened.append(x)

        return flattened

    def _split_column(
        self,
        column_dets: "Iterable[Detection]",
        central_dets: "Iterable[Detection]",
    ) -> "Iterable[Iterable[Detection]]":
        column_dets = set(column_dets)
        split_dets = []
        for central in central_dets:
            current = []
            for column in column_dets:
                if column.bbox.center[-1] > central.bbox.center[-1]:
                    current.append(column)

            column_dets.difference_update(current)
            if current:
                split_dets.append(current)

        if column_dets:
            split_dets.append(list(column_dets))

        return split_dets

    def _to_column_and_central(
        self, center_x: float, detections: "Iterable[Detection]"
    ) -> "tuple[Iterable[Detection], Iterable[Detection]]":
        column_detections = []
        central_detections = []
        for detection in detections:
            if detection.bbox.x1 <= center_x <= detection.bbox.x2:
                central_detections.append(detection)
            else:
                column_detections.append(detection)

        central_detections.sort(key=lambda x: x.bbox.center[::-1])

        return column_detections, central_detections

    def _find_center(self, detections: "Iterable[Detection]") -> float:
        import numpy as np

        x1, _, x2, _ = BBox.merge([detection.bbox for detection in detections])
        xs = np.linspace(x1, x2, self.N)
        ys = np.zeros(xs.shape)

        for detection in detections:
            ys += (detection.bbox.x1 <= xs) * (xs <= detection.bbox.x2)

        y_off = np.max(ys) * np.float_power(
            np.abs(2 * (xs - (x1 + x2) / 2) / (x2 - x1)), self.q
        )

        min_i = np.argmin(ys + y_off)
        min_x = xs[min_i]
        return min_x


class XYSorter(Postprocessor):
    """XY detection sorter."""

    def process(
        self, detections: "Iterable[Detection]"
    ) -> "Iterable[Detection]":
        return list(sorted(detections, key=lambda x: x.bbox.center[::-1]))


__all__ = [
    "ColumnSorter",
    "XYSorter",
]
