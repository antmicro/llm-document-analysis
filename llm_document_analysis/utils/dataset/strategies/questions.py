# Copyright (c) 2026 Antmicro <www.antmicro.com>
#
# SPDX-License-Identifier: Apache-2.0


"""
Module for question-answer dataset entries and regex-based strategy for liking
sources to the answer.
"""

import re
import typing
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterator, List, Union

from llm_document_analysis.extract.formats import Document, Paragraph
from llm_document_analysis.utils.dataset.strategies import (
    DatasetEntry,
    Strategy,
)

if typing.TYPE_CHECKING:
    from mistletoe.token import Token


@dataclass
class QuestionAnswer(DatasetEntry):
    """
    Simple dataset entry for question and answer.
    """

    question: str
    answer: str


@dataclass
class SourceQuestionAnswer(QuestionAnswer):
    """
    Dataset entry for question, answer, and a list of documents with specific
    paragraphs containing the answer.
    """

    question: str
    answer: str
    sources: List[Document]


class SimpleQuestionStrategy(Strategy):
    """Strategy for reading question-answer pairs."""

    def __call__(
        self, content: Union[Dict[str, Any], List[Any]]
    ) -> Iterator[DatasetEntry]:
        for item in content:
            yield QuestionAnswer(
                question=item["question"],
                answer=item["answer"],
            )


class SourceRegex(Strategy):
    """
    Strategy for parsing questions, answers, and composing a list of documents
    with relevant information selected using regex.
    """

    def __call__(
        self, content: Union[Dict[str, Any], List[Any]]
    ) -> Iterator[DatasetEntry]:
        for item in content:
            question = item["question"]
            answer = item["answer"]
            sources = item["sources"]

            yield SourceQuestionAnswer(
                question=question,
                answer=answer,
                sources=self._load_sources_of_item(sources),
            )

    @classmethod
    def _load_text_file(cls, path: Path) -> str:
        """
        Load content of a text file.

        Parameters
        ----------
        path : Path
            Path to the file to be loaded.

        Returns
        -------
        str
            Content of the file.

        Raises
        ------
        ValueError
            Raised if the file is empty.
        """
        document_content = None
        with open(path, "rt", encoding="utf-8") as fd:
            document_content = fd.read()
            if document_content.strip() == "":
                document_content = None

        if document_content is None:
            raise ValueError(
                f"Reading `{path}` failed. Content of the files seems "
                " to be empty."
            )
        return document_content

    def _load_sources_of_item(self, sources: List) -> List[Document]:
        """
        Load `Document`s from an internal list of sources.

        Parameters
        ----------
        sources : List
            List of canonical and absolute paths to Markdown files.

        Returns
        -------
        List[Document]
            List of initialised `Document` dataclass objects.
        """
        documents = []

        extraction_function = self._extract_matching_content

        for source in sources:
            document_dict = source["document"]
            filepath = Path(document_dict["path"]).resolve()
            selectors = document_dict["paragraphs"]

            document = Document(
                path=filepath,
                entries=list(
                    extraction_function(
                        path_to_document=filepath, selectors=selectors
                    )
                ),
                source_type="MARKDOWN",
            )

            documents.append(document)

        return documents

    def _tokenize_document(self, path_to_document: Path) -> List["Token"]:
        """
        Tokenize a Markdown document by converting the document into
        `Mistletoe` tokens.

        Parameters
        ----------
        path_to_document: Path
            Path to a document to be tokenized.

        Returns
        -------
        List[Token]
            List of `Mistltoe` tokens representing a document.
        """
        import mistletoe

        with open(path_to_document, "rt", encoding="utf-8") as fd:
            with mistletoe.HtmlRenderer():
                doc = mistletoe.Document(fd)
                return doc.children

    def _gather_content_recursively(self, token: "Token") -> List[str]:
        """
        Gather the content that is represented by the given token and
        all its subtokens.

        Parameters
        ----------
        token : Token
            `Mistletoe` token, which constitutes a root of tree to gather
            content from.

        Returns
        -------
        List[str]
            Content of a subtree. Each element on the list is extracted
            from a single token.
        """
        import mistletoe.block_token
        import mistletoe.span_token

        content = []

        def collect_content(node):
            if node is not None:
                # Captures content to the next heading.
                if isinstance(node, mistletoe.block_token.Heading):
                    return
                if hasattr(node, "content"):
                    if isinstance(node, mistletoe.span_token.LineBreak):
                        content.append("\n")
                    elif node.content != "":
                        content.append(node.content)

                if hasattr(node, "children") and isinstance(
                    node.children, list
                ):
                    for child in node.children:
                        collect_content(child)

        collect_content(token)
        return content

    def _extract_matching_content(
        self, path_to_document: Path, selectors: List[str]
    ) -> Iterator[Paragraph]:
        """
        Non-recursively find content based on the selectors.

        Find whole the content that exactly matches a
        paragraph title. The non-recursivity means NOT returning
        subparagraphs of the given paragraph, and returning only
        the content of the matching paragraph title.

        Parameters
        ----------
        path_to_document : Path
            Path to a document, on which matching is to be performed.
        selectors : List[str]
            List of titles, which should be matched to paragraph headings.

        Yields
        ------
        Paragraph
            Iterator to a `Paragraph` object corresponding to the following
            selector. First `Paragraph` regards first selector, second - the
            second, and so on.
        """
        import mistletoe.block_token

        for selector in selectors:
            content = ""
            keep_capturing = False

            for token in self._tokenize_document(path_to_document):
                if isinstance(token, mistletoe.block_token.Heading):
                    header = token.children[0]

                    if not hasattr(header, "content"):
                        continue

                    if header.content == selector:
                        keep_capturing = True
                    elif keep_capturing:
                        yield Paragraph(
                            headings=(selector,), sentences=(content,)
                        )
                        keep_capturing = False
                        content = ""

                elif keep_capturing:
                    content += " ".join(
                        self._gather_content_recursively(token)
                    )

            if keep_capturing:
                yield Paragraph(headings=(selector,), sentences=(content,))

    def _extract_paragraphs(
        self,
        content: str,
        start: re.Match[str] | None,
        stop: re.Match[str] | None,
        index_difference: int = 0,
    ) -> str:
        """
        Extract part of the content of the document based on `start` and
        `stop`.

        Parameters
        ----------
        content : str
            Content of the document.
        start : re.Match[str] | None
            Match of the opening heading.
        stop : re.Match[str] | None
            Match of the closing heading.
        index_difference : int
            Difference between lengths of content on which `start` and
            `stop` matches were performed. Matching an opening heading is
            performed on the entire document. Matching a closing heading
            is performed on the substring of document, past the opening
            paragraph. Difference between lengths of these two documents
            is `index_difference`.

        Returns
        -------
        str
            Extracted content of document, based of provided matches
            of headings.

        Raises
        ------
        ValueError
            Raised if requested content is empty.
        """
        _, content_starts_at = start.span()

        if stop is None:
            return content[content_starts_at:]

        content_ends_at, _ = stop.span()
        content_ends_at += index_difference

        paragraph = content[content_starts_at:content_ends_at]
        if paragraph.strip() == "":
            raise ValueError(
                "A requested paragraph is empty. "
                "Selector `{selector}` was used."
            )
        return paragraph

    def _get_closing_pattern(self, opening_heading_level: int) -> re.Pattern:
        """
        Get the regular expression pattern matching the first heading
        that should not in the content, so a closing heading.

        Parameters
        ----------
        opening_heading_level : int
            Level of the Markdonw heading in the range [1, 6] as the
            standard allows. Based on the opening heading level, the
            closing heading will be constructed.

        Returns
        -------
        re.Pattern
            Constructed regex pattern.
        """
        return re.compile(
            r"^[#]{1," + str(opening_heading_level) + r"} [\w ]+\n+",
            re.MULTILINE,
        )

    @staticmethod
    def _get_opening_pattern(selector: str) -> re.Pattern:
        """
        Get the regular expression pattern matching the first opening header,
        which means first paragraph that should be contained in the content
        selected by a given selector.

        Parameters
        ----------
        selector : str
            Title of a paragraph that has to match exactly to a Markdown
            heading. Without any `#`, just title.

        Returns
        -------
        re.Pattern
            Constructed regex pattern.
        """
        return re.compile(r"^[#]{1,6} " + selector + "\n+", re.MULTILINE)

    def _find_first_heading_of_equal_or_higher_level(
        self, content: str, current_level: int, index_difference: int = 0
    ) -> re.Match[str] | None:
        """
        Find the first heading with level of the Markdown heading equal
        or higher to the provided heading level.

        Parameters
        ----------
        content : str
            Content of a document, in which search should be performed.
        current_level : int
            Heading level in the range [1, 6].
        index_difference : int, optional
             Difference between lengths of content on which `start` and
            `stop` matches were performed. Matching an opening heading is
            performed on the entire document. Matching a closing heading
            is performed on the substring of document, past the opening
            paragraph. In other words, difference between lengths of these
            two documents is `index_difference`, by default 0.

        Returns
        -------
        re.Match[str] | None
            If found, a regular expression match object is returned.
            If not found, `None`.
        """
        closing_pattern = self._get_closing_pattern(current_level)
        document_past_opening_heading = content[index_difference:]
        return re.search(closing_pattern, document_past_opening_heading)

    def _calculate_index_difference(self, opening_match: re.Match[str]) -> int:
        """
        Calculate the index of the of opening match.

        Matching of an opening heading is performed on the entire document.
        Matching a closing heading is performed on the substring of document,
        past a header of an opening paragraph. In other words, difference
        between lengths of these two contents is `index_difference`.

        Parameters
        ----------
        opening_match : re.Match[str]
            Opening match object performed on an entire content of a document.

        Returns
        -------
        int
            Calculated index difference.
        """
        _, index_difference = opening_match.span()
        index_difference += 1
        return index_difference


class SourceRegexRecursive(SourceRegex):
    """
    SourceRegex with recursive selection of paragraphs.
    """

    def _extract_matching_content(
        self, path_to_document: Path, selectors: List[str]
    ) -> Iterator[Paragraph]:
        """
        Recursively extract a content of a document based on selectors.

        Parameters
        ----------
        path_to_document : Path
            Path to a document.
        selectors : List[str]
            List of paragraph titles.

        Yields
        ------
        Paragraph
            `Paragraph`, made of title and content, found in a document.

        Raises
        ------
        ValueError
            Raised if content of a document is empty.
        """
        from nltk.tokenize import sent_tokenize

        document_content = self._load_text_file(path=path_to_document)
        if document_content is None:
            raise ValueError(
                f"Reading `{path_to_document}` failed. Content of the "
                "files seems to be empty."
            )

        for selector in selectors:
            opening_heading_pattern = self._get_opening_pattern(
                selector=selector
            )
            opening_heading = re.search(
                opening_heading_pattern, document_content
            ).group()

            heading_level = self._determine_heading_level(opening_heading)
            closing_heading_pattern = self._get_closing_pattern(heading_level)

            opening_match = re.search(
                opening_heading_pattern, document_content
            )
            index_difference = self._calculate_index_difference(opening_match)

            document_past_opening_heading = document_content[index_difference:]
            closing_match = re.search(
                closing_heading_pattern, document_past_opening_heading
            )

            content = self._extract_paragraphs(
                content=document_content,
                index_difference=index_difference,
                start=opening_match,
                stop=closing_match,
            ).strip()

            yield Paragraph(
                headings=(selector,), sentences=sent_tokenize(content)
            )

    def _determine_heading_level(self, line_with_markdown_heading: str) -> int:
        """
        Determine heading level of a Markdown heading.

        Parameters
        ----------
        line_with_markdown_heading : str
            Line containing a Markdown heading.

        Returns
        -------
        int
            Heading level.
        """
        return line_with_markdown_heading.count("#")
