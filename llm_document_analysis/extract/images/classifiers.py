# Copyright (c) 2026 Antmicro <www.antmicro.com>
#
# SPDX-License-Identifier: Apache-2.0


"""
Module containing image classifiers.
"""

from abc import ABC, abstractmethod

from llm_document_analysis.extract.images.base import ImagePipelineStage
from llm_document_analysis.extract.images.types import (
    Classification,
    ImageInput,
)


class ImageClassifier(ImagePipelineStage, ABC):
    """Assigns a class label to an image."""

    @classmethod
    def config_name(cls) -> str:
        if cls.__name__ == "ImageClassifier":
            return "classifier"
        return cls.__name__.lower()

    @abstractmethod
    def classify(self, image: ImageInput) -> Classification:
        ...


class StaticClassifier(ImageClassifier):
    """Assigns the same label to every image."""

    def __init__(self, label: str = "generic") -> None:
        """
        Sets the label returned for every image.

        Parameters
        ----------
        label : str
            Label assigned to every image
        """
        self.label = label

    def classify(self, image: ImageInput) -> Classification:
        return Classification(label=self.label, score=1.0)
