# Copyright (c) 2026 Antmicro <www.antmicro.com>
#
# SPDX-License-Identifier: Apache-2.0


"""
Parser for MyST/Markdown documents.
"""

import io
import typing
from typing import Any, Dict, Iterator, List, Optional

from llm_document_analysis.extract.formats import (
    Extension,
    ParserException,
    ParserResult,
    Table,
)
from llm_document_analysis.extract.parsers.base import Parser

if typing.TYPE_CHECKING:
    from docutils.nodes import Node
    from markdown_it.token import Token


class MystParser(
    Parser, source_type="myst", extensions=[Extension(text="md")]
):
    """MyST/Markdown parser."""

    HEADING_TO_LEVEL = {
        "h1": 0,
        "h2": 1,
        "h3": 2,
    }

    def __init__(
        self,
        table_format: Table.Format = Table.Format.MARKDOWN,
        table_parser_config: Dict[str, Any] = None,
        table_renderer_config: Dict[str, Any] = None,
    ):
        from docutils.nodes import Node  # noqa: F401
        from markdown_it.token import Token  # noqa: F401

        # Save table parser config
        self.table_parser_config = (
            table_parser_config if table_parser_config else {}
        )

        # Setup renderer
        self.table_renderer = (
            Table.get_table_renderer(
                table_format,
                table_renderer_config if table_renderer_config else {},
            )
            if table_format
            else None
        )

    @classmethod
    def _is_heading(cls, token: "Token") -> bool:
        """
        Verifies whether a given token is a heading.

        Parameters
        ----------
        token : Token
            Token to verify

        Returns
        -------
        bool
            True if the token is heading. Otherwise, false
        """
        return (
            token.tag in cls.HEADING_TO_LEVEL.keys()
            and token.type == "heading_open"
        )

    def _render_docutils_table(self, node: "Node") -> str:
        from docutils.core import publish_from_doctree
        from docutils.nodes import table as DocutilsTable
        from docutils.utils import new_document

        is_table = isinstance(node, DocutilsTable)
        if is_table:
            parent = node.parent
            document = new_document("")
            document.append(node)
        else:
            document = node
        table = Table.from_source(
            content=str(publish_from_doctree(document, writer_name="html")),
            table_format=Table.Format.HTML,
            table_parser_config=self.table_parser_config,
        )

        # Setup node back to the current document
        if is_table and parent:
            parent.setup_child(node)

        if table is None:
            raise ParserException("Could not parse table")

        return self.table_renderer(table)

    def _render_tokens_table(self, tokens: List["Token"]) -> str:
        from myst_parser.config.main import MdParserConfig
        from myst_parser.mdit_to_docutils.base import DocutilsRenderer
        from myst_parser.parsers.mdit import create_md_parser

        config = MdParserConfig(enable_extensions=["colon_fence"])
        parser = create_md_parser(config, DocutilsRenderer)

        try:
            document = parser.renderer.render(tokens, parser.options, {})
        except ValueError as error:
            raise ParserException(str(error))

        return self._render_docutils_table(document)

    def _get_result(
        self, headings: List[str], tokens: List["Token"]
    ) -> Optional[ParserResult]:
        """
        Extracts parser result from a list of tokens.

        Parameters
        ----------
        headings : List[str]
            Current headings.
        tokens : List[Token]
            Tokens to use for extraction.

        Returns
        -------
        Optional[ParserResult]
            Result with headings and raw paragraph.
            `None` if the result is empty.
        """
        list_type = None
        ordered_item_counter = 1

        skip = False
        h = list(filter(lambda x: x, headings))
        raw_parts = []
        for token in tokens:
            if skip:
                continue
            if self._is_heading(token):
                # Stop processing tokens when a new heading is encountered
                break
            p = ""
            if token.type == "heading_open":
                level = int(token.tag[1])
                p = "#" * level + " "
            elif token.type == "code_block":
                p = f"{token.markup}\n{token.content}\n{token.markup}\n"
            elif token.type in ("fence", "colon_fence"):
                if "table" in token.info:
                    p = self._render_tokens_table([token])
                else:
                    p = f"\n{token.markup}{token.info}\n"
                    p += f"{token.content}{token.markup}\n"
            elif token.type == "table_open":
                begin = tokens.index(token)
                end_token = next(
                    filter(lambda x: x.type == "table_close", tokens[begin:]),
                    None,
                )
                if end_token:
                    skip = True
                    end = tokens.index(end_token)
                    p = self._render_tokens_table(tokens[begin : end + 1])
            elif token.type == "table_close":
                skip = False
            elif token.type == "list_item_open":
                if list_type == "ordered":
                    p = f"{ordered_item_counter}{token.markup} "
                    ordered_item_counter += 1
                else:
                    p = f"{token.markup} "

            elif token.type in [
                "paragraph_close",
                "bullet_list_open",
                "bullet_list_close",
                "ordered_list_open",
                "ordered_list_close",
                "list_item_close",
            ]:
                p = "\n"
                if token.type == "bullet_list_open":
                    list_type = "bullet"
                elif token.type == "ordered_list_open":
                    list_type = "ordered"
                    ordered_item_counter = 1
                elif token.type in ("bullet_list_close", "ordered_list_close"):
                    list_type = None
            else:
                p = token.content
            raw_parts.append(p)

        if raw := "".join(raw_parts).strip():
            return ParserResult(
                raw=raw.strip(), headings=[heading.strip() for heading in h]
            )
        return None

    def _prepare_content(self, raw: io.BufferedReader) -> Any:
        return raw.read().decode()

    def _scrap(self, content: Any) -> Iterator[ParserResult]:
        from markdown_it.renderer import RendererHTML
        from myst_parser.config.main import MdParserConfig
        from myst_parser.parsers.mdit import create_md_parser

        parser = create_md_parser(
            MdParserConfig(enable_extensions=["colon_fence"]), RendererHTML
        )
        tokens = parser.parse(content)

        headings = [None] * len(self.HEADING_TO_LEVEL)
        prev_head = None

        for i, token in enumerate(tokens):
            # Heading annotation
            if not self._is_heading(token):
                continue

            # Non-empty heading
            heading_name = tokens[i + 1].content
            if not heading_name:
                continue

            # Not the first heading
            if prev_head is not None:
                pr = self._get_result(headings, tokens[prev_head + 2 : i])
                if pr:
                    yield pr

            # Update head and headings
            prev_head = i
            level = self.HEADING_TO_LEVEL[token.tag]

            # Clean lower levels
            headings[level] = heading_name
            for i in range(level + 1, len(self.HEADING_TO_LEVEL)):
                headings[i] = None

        # Last heading
        if prev_head is not None:
            if pr := self._get_result(
                headings, tokens[prev_head + 2 : len(tokens)]
            ):
                yield pr
