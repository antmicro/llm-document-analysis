# Copyright (c) 2026 Antmicro <www.antmicro.com>
#
# SPDX-License-Identifier: Apache-2.0


"""
Module containing image extractors.
"""

from abc import ABC, abstractmethod

from llm_document_analysis.config import Configurable
from llm_document_analysis.extract.images.types import Extraction, ImageInput


class ImageExtractor(Configurable, ABC):
    """Extract information the image contains into text."""

    @abstractmethod
    def extract(self, image: ImageInput, label: str) -> Extraction:
        ...
