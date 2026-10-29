# Copyright (c) 2026 Antmicro <www.antmicro.com>
#
# SPDX-License-Identifier: Apache-2.0


"""
Module containing image extraction formatters.
"""

from abc import ABC, abstractmethod
from typing import Iterator

from llm_document_analysis.extract.formats import ParserResult
from llm_document_analysis.extract.images.base import ImagePipelineStage
from llm_document_analysis.extract.images.types import Extraction


class ImageFormatter(ImagePipelineStage, ABC):
    """Turns an extraction into parser results."""

    @classmethod
    def config_name(cls) -> str:
        if cls.__name__ == "ImageFormatter":
            return "formatter"
        return cls.__name__.lower()

    @abstractmethod
    def format(self, extraction: Extraction) -> Iterator[ParserResult]:
        ...


class PlainFormatter(ImageFormatter):
    """Forwards the extracted text."""

    def format(self, extraction: Extraction) -> Iterator[ParserResult]:
        yield ParserResult(raw=extraction.text, headings=[])
