# Copyright (c) 2026 Antmicro <www.antmicro.com>
#
# SPDX-License-Identifier: Apache-2.0


"""
Module with markitdown-based parser for Microsoft Office
formats: `docx`, `pptx`, and `xlsx`.
"""

import io
import re
import typing
from enum import Enum
from typing import Any, Iterator

from llm_document_analysis.extract.formats import Extension, ParserResult
from llm_document_analysis.extract.parsers.base import Parser

if typing.TYPE_CHECKING:
    from markitdown._markitdown import DocumentConverterResult


class OfficeFormat(Enum):
    """Enum with handled Microsoft Office formats."""

    DOCX = ".docx"
    PPTX = ".pptx"
    XLSX = ".xlsx"


class OfficeParser(
    Parser,
    source_type="Microsoft Office Formats",
    extensions=[
        Extension(text="docx"),
        Extension(text="pptx"),
        Extension(text="xlsx"),
    ],
):
    """
    Parser for Microsoft Office documents including:
    - Word documents (docx),
    - PowerPoint presentations (pptx),
    - and Excel spreadsheets (xlsx).
    """

    def __init__(self):
        """Initialise a markitdown parser."""
        from markitdown import MarkItDown

        self.parser = MarkItDown()
        self.next_file_format = None

    def _prepare_content(self, raw: io.BufferedReader) -> str:
        if not raw.readable():
            raise ResourceWarning(
                f"{self.__class__.__name__} detected that"
                f" `{raw.name}` is not readable."
            )

        if "b" not in raw.mode:
            raise ResourceWarning(
                f"{self.__class__.__name__} detected that"
                f"`{raw.name}` was opened in a text mode."
                "Open the file in a binary mode instead."
            )

        # Discover file format based on file extension.
        filename = raw.name.lower()
        self.next_file_format = None
        for extension in OfficeFormat:
            if filename.endswith(extension.value):
                self.next_file_format = extension

        if self.next_file_format is None:
            raise TypeError(
                f"Provided file {filename} has an extension that cannot be "
                f"handled by {self.__class__.__name__}."
            )
        return self.parser.convert_stream(raw)

    def _scrap(self, content: Any) -> Iterator[ParserResult]:
        mapping = {
            OfficeFormat.DOCX: self._scrap_docx,
            OfficeFormat.PPTX: self._scrap_pptx,
            OfficeFormat.XLSX: self._scrap_xlsx,
        }
        yield from mapping[self.next_file_format](content)

    def _scrap_docx(
        self, content: "DocumentConverterResult"
    ) -> Iterator[ParserResult]:
        yield ParserResult(
            headings=[content.title] if content.title else [],
            raw=content.text_content.strip(),
        )

    def _scrap_pptx(
        self, content: "DocumentConverterResult"
    ) -> Iterator[ParserResult]:
        text_content = content.text_content

        slides = re.split(r"<!-- Slide number: \d+ -->", text_content)
        non_empty_slides = [slide.strip() for slide in slides if slide.strip()]

        for slide in non_empty_slides:
            slide_title = slide.split("\n")[0]

            yield ParserResult(headings=[slide_title], raw=slide.strip())

    def _scrap_xlsx(
        self, content: "DocumentConverterResult"
    ) -> Iterator[ParserResult]:
        text_content = content.text_content

        sheets = text_content.split("\n\n")
        non_empty_sheets = [sheet.strip() for sheet in sheets if sheet.strip()]

        for sheet in non_empty_sheets:
            sheet_title = sheet.split("\n")[0]
            yield ParserResult(headings=[sheet_title], raw=sheet.strip())


__all__ = ["OfficeParser"]
