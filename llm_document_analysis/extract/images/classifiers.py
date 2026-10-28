# Copyright (c) 2026 Antmicro <www.antmicro.com>
#
# SPDX-License-Identifier: Apache-2.0


"""
Module containing image classifiers.
"""

from abc import ABC, abstractmethod

from llm_document_analysis.config import Configurable
from llm_document_analysis.extract.images.types import (
    Classification,
    ImageInput,
)


class ImageClassifier(Configurable, ABC):
    """Assigns a class label to an image."""

    @abstractmethod
    def classify(self, image: ImageInput) -> Classification:
        ...
