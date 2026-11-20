# Copyright (c) 2026 Antmicro <www.antmicro.com>
#
# SPDX-License-Identifier: Apache-2.0


"""
Module containing image preprocessors.
"""

import io
from abc import ABC, abstractmethod

from PIL import Image, ImageFilter

from llm_document_analysis.extract.images.base import ImagePipelineStage
from llm_document_analysis.extract.images.types import ImageInput


class ImagePreprocessor(ImagePipelineStage, ABC):
    """Prepares an image before it is classified and extracted."""

    @classmethod
    def config_name(cls) -> str:
        if cls.__name__ == "ImagePreprocessor":
            return "preprocessor"
        return cls.__name__.lower()

    @abstractmethod
    def preprocess(self, image: ImageInput) -> ImageInput:
        ...


class PassthroughPreprocessor(ImagePreprocessor):
    """Returns the image unchanged."""

    def preprocess(self, image: ImageInput) -> ImageInput:
        return image


