# Copyright (c) 2026 Antmicro <www.antmicro.com>
#
# SPDX-License-Identifier: Apache-2.0


"""Module containing the PDF parser."""

import io
import json
import os
from typing import Any, Iterator

from docling.document_converter import DocumentConverter

from llm_document_analysis.extract.formats import (
    Extension,
    ParserResult,
)
from llm_document_analysis.extract.parsers.base import Parser
from llm_document_analysis.extract.parsers.myst import MystParser

FileOrPath = str | os.PathLike[str] | io.BufferedReader


class PDFParser(Parser, source_type="pdf", extensions=[Extension(text="pdf")]):
    """docling-based PDF parser."""

    def __init__(self) -> None:
        self.pdf_converter = DocumentConverter()
        self.markdown_parser = MystParser()

    def _prepare_content(self, raw: io.BufferedReader) -> Any:
        return raw

    def _scrap(self, content: Any) -> Iterator[ParserResult]:
        text = self.pdf_converter.convert(content)
        markdown = text.document.export_to_markdown()

        with open("cr-parsed.json", "w", encoding="utf-8") as f:
            f.write(json.dumps(text.document.export_to_dict()))

        lines = markdown.split("\n")
        paragraph = []
        headings = []

        for line in lines:
            if line.startswith("#"):
                if not paragraph:
                    continue

                complete_paragraph = paragraph
                complete_headings = headings

                paragraph = []
                headings = [line.lstrip("# ")]

                yield ParserResult(
                    headings=complete_headings,
                    raw="\n".join(complete_paragraph),
                )

            paragraph.append(line)

    def __call__(self, file: FileOrPath) -> Iterator[ParserResult]:
        yield from self._scrap(file)
