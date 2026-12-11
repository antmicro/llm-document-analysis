# Copyright (c) 2026 Antmicro <www.antmicro.com>
#
# SPDX-License-Identifier: Apache-2.0


"""Module containing the PDF parser."""

import html
import io
import os
import re
from typing import Any, Iterator, List, Optional, Tuple

import tiktoken
from docling.datamodel.base_models import InputFormat
from docling.datamodel.document import DocItemLabel
from docling.datamodel.pipeline_options import (
    PdfPipelineOptions,
    PictureDescriptionVlmOptions,
)
from docling.document_converter import DocumentConverter, PdfFormatOption
from docling_core.types.doc import ContentLayer
from docling_core.types.doc.document import DoclingDocument
from langchain_text_splitters import MarkdownHeaderTextSplitter

from llm_document_analysis.extract.formats import (
    BBox,
    Extension,
    ParserResult,
)
from llm_document_analysis.extract.parsers.base import Parser

FileOrPath = str | os.PathLike[str] | io.BufferedReader


class PDFParser(Parser, source_type="pdf", extensions=[Extension(text="pdf")]):
    """docling-based PDF parser."""

    # Reuse DocumentConverter with loaded models across documents
    _converter_cache: dict = {}

    def __init__(
        self,
        chunk_size: int = 400,
        overlap: bool = False,
        describe_images: bool = False,
        description_model: Optional[str] = None,
        description_prompt: Optional[str] = None,
    ) -> None:
        self.chunk_size = chunk_size
        self.overlap = overlap
        self.markdown_splitter = MarkdownHeaderTextSplitter(
            [
                ("#", "Header 1"),
                ("##", "Header 2"),
                ("###", "Header 3"),
            ]
        )
        self.encoding = tiktoken.get_encoding("cl100k_base")
        self._location_labels = {
            DocItemLabel.TEXT,
            DocItemLabel.LIST_ITEM,
            DocItemLabel.SECTION_HEADER,
            DocItemLabel.CAPTION,
            DocItemLabel.TITLE,
        }

        cache_key = (describe_images, description_model, description_prompt)
        converter = PDFParser._converter_cache.get(cache_key)
        if converter is None:
            format_options = (
                {
                    InputFormat.PDF: PdfFormatOption(
                        pipeline_options=PdfPipelineOptions(
                            generate_picture_images=True,
                            do_picture_description=True,
                            picture_description_options=PictureDescriptionVlmOptions(
                                repo_id=description_model,
                                prompt=description_prompt,
                            ),
                        )
                    ),
                }
                if describe_images
                else None
            )
            converter = DocumentConverter(format_options=format_options)
            PDFParser._converter_cache[cache_key] = converter
        self.pdf_converter = converter

    def _prepare_content(self, raw: io.BufferedReader) -> Any:
        return raw

    @staticmethod
    def _normalize(text: str) -> str:
        """
        Normalizes text for matching against document items.

        Unescapes HTML entities and backslash escapes, removes
        markdown syntax and non-printable characters, and
        collapses whitespace.

        Parameters
        ----------
        text : str
            Text to normalize

        Returns
        -------
        str
            Normalized text
        """
        text = html.unescape(text)
        text = text.replace("\\", "")
        text = re.sub(r"[|\*\-#>`]", " ", text)
        text = re.sub(r"[\ue000-\uf8ff\u2000-\u206f]", " ", text)
        text = re.sub(r"\s+", " ", text)
        return text.strip()

    @staticmethod
    def _first_provenance(item: Any) -> Optional[Tuple[int, BBox]]:
        """
        Extracts the page number and bounding box of the first provenance
        entry of a document item.

        Parameters
        ----------
        item : Any
            A docling document item

        Returns
        -------
        Optional[Tuple[int, BBox]]
            Page number and bounding box
        """
        prov = getattr(item, "prov", None)
        if not prov:
            return None
        box = prov[0].bbox
        return (
            prov[0].page_no,
            BBox(
                left=box.l,
                top=box.t,
                right=box.r,
                bottom=box.b,
                origin=box.coord_origin.value,
            ),
        )

    def _collect_items(
        self, doc: DoclingDocument
    ) -> List[Tuple[str, Optional[int], Optional[BBox]]]:
        """
        Collects body-layer text items of the document in reading order.

        Parameters
        ----------
        doc : DoclingDocument
            Document in the docling format

        Returns
        -------
        List[Tuple[str, Optional[int], Optional[BBox]]]
            Normalized text, page number, and bounding box of each item
        """
        items = []
        for item, _ in doc.iterate_items():
            if item.content_layer != ContentLayer.BODY:
                continue
            if item.label not in self._location_labels:
                continue
            text = (item.text or "").strip()
            if not text:
                continue
            prov = self._first_provenance(item)
            page, bbox = prov if prov else (None, None)
            items.append((self._normalize(text), page, bbox))
        return items

    def _locate_splits(
        self,
        doc: DoclingDocument,
        splits: List[Any],
    ) -> List[Optional[Tuple[int, BBox]]]:
        """
        Locates markdown splits using the first document item whose
        normalized text appears in the split content.

        Parameters
        ----------
        doc : DoclingDocument
            Document in the docling format
        splits : List[Any]
            Markdown splits of the document

        Returns
        -------
        List[Optional[Tuple[int, BBox]]]
            Page number and bounding box of each split, or None
        """
        items = self._collect_items(doc)
        locations = []
        current_location = 0
        for split in splits:
            content = self._normalize(split.page_content)
            found = None
            for item in range(current_location, len(items)):
                text, page, bbox = items[item]
                if len(text) >= 8 and text in content:
                    if page is not None:
                        found = (page, bbox)
                    current_location = item + 1
                    break
            locations.append(found)
        return locations

    @staticmethod
    def _fill_missing_locations(
        locations: List[Optional[Tuple[int, BBox]]],
    ) -> List[Optional[Tuple[int, BBox]]]:
        """
        Fills in the locations of splits that could not be located
        with the location of the closest preceding located split.

        Splits consisting only of tables or images contain no matchable
        text, but they follow the content they belong to, so the
        preceding location is a good approximation.

        Parameters
        ----------
        locations : List[Optional[Tuple[int, BBox]]]
            Locations of the markdown splits, in order

        Returns
        -------
        List[Optional[Tuple[int, BBox]]]
            Locations with the missing entries filled in
        """
        filled = []
        last: Optional[Tuple[int, BBox]] = None
        for location in locations:
            if location is not None:
                last = location
            filled.append(last)
        return filled

    def _chunk_markdown(
        self, doc: DoclingDocument, markdown: str
    ) -> Iterator[ParserResult]:
        """
        Groups markdown splits into chunks of at most chunk_size tokens.

        Parameters
        ----------
        doc : DoclingDocument
            Document in the docling format
        markdown : str
            Markdown export of the document

        Yields
        ------
        ParserResult
            Text chunk with headings and page location
        """
        splits = self.markdown_splitter.split_text(markdown)
        locations = self._fill_missing_locations(
            self._locate_splits(doc, splits)
        )

        token_count = 0
        headings: List[str] = []
        paragraph: List[str] = []
        chunk_location: Optional[Tuple[int, BBox]] = None

        for split, location in zip(splits, locations):
            current_headings = list(split.metadata.values())
            headings.extend(current_headings)

            current_paragraph = (
                "\n".join(current_headings) + "\n" + split.page_content
            )
            paragraph.append(current_paragraph)

            if chunk_location is None:
                chunk_location = location

            tokens = len(self.encoding.encode(current_paragraph))
            token_count += tokens

            if token_count >= self.chunk_size:
                page, bbox = chunk_location if chunk_location else (None, None)
                yield ParserResult(
                    headings=headings,
                    raw="\n".join(paragraph),
                    page=page,
                    bbox=bbox,
                )
                token_count = tokens if self.overlap else 0
                headings = current_headings if self.overlap else []
                paragraph = [current_paragraph] if self.overlap else []
                chunk_location = location if self.overlap else None

        page, bbox = chunk_location if chunk_location else (None, None)
        yield ParserResult(
            headings=headings,
            raw="\n".join(paragraph),
            page=page,
            bbox=bbox,
        )

    def _scrap(self, content: Any) -> Iterator[ParserResult]:
        """
        Parses the document and yields chunks of markdown text.

        Parameters
        ----------
        content : Any
            Document loaded using `_prepare_content`

        Yields
        ------
        ParserResult
            Text chunk with headings and page location
        """
        text = self.pdf_converter.convert(content)
        doc = text.document
        markdown = doc.export_to_markdown()

        if self.chunk_size:
            yield from self._chunk_markdown(doc, markdown)
        else:
            yield ParserResult(
                headings=[],
                raw=markdown,
            )

    def __call__(self, file: FileOrPath) -> Iterator[ParserResult]:
        yield from self._scrap(file)
