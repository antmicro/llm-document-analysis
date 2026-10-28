# Copyright (c) 2026 Antmicro <www.antmicro.com>
#
# SPDX-License-Identifier: Apache-2.0


"""
Module containing image extraction formatters.
"""

from abc import ABC, abstractmethod
from typing import Iterator

from llm_document_analysis.config import Configurable
from llm_document_analysis.extract.formats import ParserResult
from llm_document_analysis.extract.images.types import Extraction


class ImageFormatter(Configurable, ABC):
    """Turns an extraction into parser results."""

    @abstractmethod
    def format(self, extraction: Extraction) -> Iterator[ParserResult]:
        ...


class PlainFormatter(ImageFormatter):
    """Forwards the extracted text."""

    def format(self, extraction: Extraction) -> Iterator[ParserResult]:
        yield ParserResult(raw=extraction.text, headings=[])
