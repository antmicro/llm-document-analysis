# Copyright (c) 2026 Antmicro <www.antmicro.com>
#
# SPDX-License-Identifier: Apache-2.0


"""
Module containing image routers.
"""

from abc import ABC, abstractmethod

from llm_document_analysis.extract.images.base import ImagePipelineStage
from llm_document_analysis.extract.images.types import Classification


class ImageRouter(ImagePipelineStage, ABC):
    """Chooses which extractor to use for a classification."""

    @classmethod
    def config_name(cls) -> str:
        if cls.__name__ == "ImageRouter":
            return "router"
        return cls.__name__.lower()

    @abstractmethod
    def route(self, classification: Classification) -> str:
        ...


class PassthroughRouter(ImageRouter):
    """Routes to the extractor matching the predicted label."""

    def route(self, classification: Classification) -> str:
        return classification.label
