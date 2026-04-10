# Copyright (c) 2026 Antmicro <www.antmicro.com>
#
# SPDX-License-Identifier: Apache-2.0


"""Module containing the PDF parser."""

import io
import os
from typing import Any, Iterator

import tiktoken
from docling.document_converter import DocumentConverter
from langchain_text_splitters import MarkdownHeaderTextSplitter

from llm_document_analysis.extract.formats import (
    Extension,
    ParserResult,
)
from llm_document_analysis.extract.parsers.base import Parser

FileOrPath = str | os.PathLike[str] | io.BufferedReader


class PDFParser(Parser, source_type="pdf", extensions=[Extension(text="pdf")]):
    """docling-based PDF parser."""

    def __init__(self, chunk_size: int = 400, overlap: bool = False) -> None:
        self.chunk_size = chunk_size
        self.overlap = overlap
        self.pdf_converter = DocumentConverter()
        self.markdown_splitter = MarkdownHeaderTextSplitter(
            [
                ("#", "Header 1"),
                ("##", "Header 2"),
                ("###", "Header 3"),
            ]
        )
        self.encoding = tiktoken.get_encoding("cl100k_base")

    def _prepare_content(self, raw: io.BufferedReader) -> Any:
        return raw

    def _scrap(self, content: Any) -> Iterator[ParserResult]:
        text = self.pdf_converter.convert(content)
        markdown = text.document.export_to_markdown()
        splits = self.markdown_splitter.split_text(markdown)

        token_count = 0
        headings = []
        paragraph = []

        for split in splits:
            current_headings = list(split.metadata.values())
            headings.extend(current_headings)

            current_paragraph = (
                "\n".join(current_headings) + "\n" + split.page_content
            )
            paragraph.append(current_paragraph)

            tokens = len(self.encoding.encode(current_paragraph))
            token_count += tokens

            if token_count >= self.chunk_size:
                yield ParserResult(
                    headings=headings,
                    raw="\n".join(paragraph),
                )
                token_count = tokens if self.overlap else 0
                headings = current_headings if self.overlap else []
                paragraph = [current_paragraph] if self.overlap else []

        yield ParserResult(
            headings=headings,
            raw="\n".join(paragraph),
        )

    def __call__(self, file: FileOrPath) -> Iterator[ParserResult]:
        yield from self._scrap(file)
