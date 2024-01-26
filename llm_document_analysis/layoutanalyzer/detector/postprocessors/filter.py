# Copyright (c) 2026 Antmicro <www.antmicro.com>
#
# SPDX-License-Identifier: Apache-2.0


"""Module containing postprocessors used for filtering."""

from typing import TYPE_CHECKING, Iterable, Type

from llm_document_analysis.layoutanalyzer.detector.postprocessors.base import (
    Postprocessor,
)

if TYPE_CHECKING:
    from llm_document_analysis.layoutanalyzer.detector.base import Detection


class OverlapFilter(Postprocessor):
    """
    Filter that removes overlapping detections with different
    horizontal projections.
    """

    def __init__(
        self,
        detection_types: "Iterable[Type[Detection]]",
        threshold=0.05,
        iou_eps=0.05,
    ):
        self.detection_types = detection_types
        self.threshold = threshold
        self.iou_eps = iou_eps

    def process(
        self, detections: "Iterable[Detection]"
    ) -> "Iterable[Detection]":
        return list(
            filter(lambda x: self._should_stay(x, detections), detections)
        )

    def _should_stay(
        self, target: "Detection", others: "Iterable[Detection]"
    ) -> bool:
        for other in others:
            if target == other:
                continue

            if other.bbox.ioa(target.bbox) < self.threshold:
                continue

            if (
                abs(1 - target.bbox.proj_x.iou(other.bbox.proj_x))
                < self.iou_eps
            ):
                continue

            if target.score and other.score and target.score > other.score:
                continue

            return False

        return True


__all__ = [
    "OverlapFilter",
]
