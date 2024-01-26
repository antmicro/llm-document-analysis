# Copyright (c) 2026 Antmicro <www.antmicro.com>
#
# SPDX-License-Identifier: Apache-2.0


"""Module containing classes for layout detection."""
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, Iterator

from llm_document_analysis.layoutanalyzer.page import BBox


@dataclass
class ModelPred:
    """Element obtained using layout detection."""

    bbox: BBox
    score: float
    pred: int


class Model(ABC):
    """Abstract class for document layout detection model."""

    def __init__(self, batch_size, **kwargs):
        self.batch_size = batch_size

    def analyze(self, im: Any | list[Any]) -> Iterator[list[ModelPred]]:
        """
        Images should be in HxWxC format.
        """
        if not isinstance(im, list):
            im = [im]

        for i in range(0, len(im), self.batch_size):
            batch = im[i : i + self.batch_size]
            preds = self._predict(batch)
            for s, p in zip(batch, preds):
                h, w = s.shape[:2]

                yield p

    @abstractmethod
    def _predict(self, batch: list[Any]) -> list[list[ModelPred]]:
        """
        Predict ModelPreds from images in HxWxC format.
        """
        ...
