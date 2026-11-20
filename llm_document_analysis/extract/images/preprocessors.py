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


class SharpenPreprocessor(ImagePreprocessor):
    """
    Sharpens the image with an unsharp mask.
    """

    def __init__(
        self, radius: float = 2.0, percent: int = 150, threshold: int = 3
    ) -> None:
        """
        Sets the strength of the unsharp mask.

        Parameters
        ----------
        radius : float
            Radius of the blur the image is compared against, in pixels
        percent : int
            Strength of the sharpening, in percent
        threshold : int
            Minimum brightness difference of the sharpened pixels
        """
        self.radius = radius
        self.percent = percent
        self.threshold = threshold

    def preprocess(self, image: ImageInput) -> ImageInput:
        picture = Image.open(io.BytesIO(image.data))
        if picture.mode not in ("L", "LA", "RGB", "RGBA"):
            picture = picture.convert("RGB")
        sharpened = picture.filter(
            ImageFilter.UnsharpMask(self.radius, self.percent, self.threshold)
        )
        output = io.BytesIO()
        sharpened.save(output, format="PNG")
        return ImageInput(data=output.getvalue(), format="png")
