# Copyright (c) 2026 Antmicro <www.antmicro.com>
#
# SPDX-License-Identifier: Apache-2.0


"""Module containing helper detectors."""

from itertools import chain
from typing import Iterable, Iterator, Optional, Type

from llm_document_analysis.layoutanalyzer.detector.base import (
    Detection,
    Detector,
)


class ChainDetector(Detector):
    """Detector for chaining multiple detectors."""

    utility = True

    def __init__(self, *detectors: Detector):
        if detectors:
            super().__init__(
                inputs=detectors[0].inputs,
                outputs=detectors[-1].outputs,
            )
        else:
            super().__init__()
        self.detectors = detectors

    def detect(self, detection: Detection) -> Iterator[Detection]:
        dets = [(self.detectors, detection)]
        while dets:
            detectors, cur_detection = dets.pop(0)

            if not detectors:
                yield cur_detection
                continue

            detector = detectors[0]
            new_detections = list(detector(cur_detection))

            for new_detection in new_detections:
                dets.append((detectors[1:], new_detection))


class DispatchDetector(Detector):
    """Detector for selecting detectors using their input types."""

    utility = True

    def __init__(self, *detectors: Detector) -> None:
        super().__init__(
            inputs=list(set(chain(*[det.inputs for det in detectors]))),
            outputs=list(set(chain(*[det.outputs for det in detectors]))),
        )
        self.detectors = detectors

        self._detector_map = {}
        for detector in reversed(detectors):
            for input in detector.inputs:
                self._detector_map[input] = detector

    def detect(self, detection: Detection) -> Iterator[Detection]:
        detector = self._detector_map[detection.__class__]
        children = list(detector(detection))
        yield from children


class DropDetector(Detector):
    """
    Detector that accepts every detection and does nothing.
    Useful when paired with `DispatchDetector`.
    """

    utility = True

    inputs = Detection.types

    def __init__(
        self, detections: Optional[Iterable[Type[Detection]]] = None
    ) -> None:
        super().__init__(inputs=detections)

    def detect(self, detection: Detection) -> Iterator[Detection]:
        return
        yield


class ForwardDetector(Detector):
    """
    Detector that forwards every detection.
    Useful when paired with `DispatchDetector`.
    """

    utility = True

    inputs = Detection.types
    outputs = Detection.types

    def __init__(
        self, detections: Optional[Iterable[Type[Detection]]] = None
    ) -> None:
        super().__init__(inputs=detections, outputs=detections)

    def detect(self, detection: Detection) -> Iterator[Detection]:
        yield detection


class UnionDetector(Detector):
    """
    Detector that merges results from multiple detectors.
    """

    utility = True

    def __init__(self, *detectors: Detector) -> None:
        super().__init__(
            inputs=set.intersection(
                *[set(detector.inputs) for detector in detectors]
            ),
            outputs=set.union(
                *[set(detector.outputs) for detector in detectors]
            ),
        )
        self.detectors = detectors

    def detect(self, detection: Detection) -> Iterator[Detection]:
        for detector in self.detectors:
            yield from detector(detection)


__all__ = [
    "ChainDetector",
    "DispatchDetector",
    "DropDetector",
    "ForwardDetector",
    "UnionDetector",
]
