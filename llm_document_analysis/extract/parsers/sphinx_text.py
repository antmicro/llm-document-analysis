# Copyright (c) 2026 Antmicro <www.antmicro.com>
#
# SPDX-License-Identifier: Apache-2.0


"""Module containing Sphinx text parsers."""
import io
import re
import typing
from typing import Any, Dict, Iterator, List

from docutils.nodes import SparseNodeVisitor

from llm_document_analysis.extract.formats import (
    Extension,
    ParserException,
    ParserResult,
    Table,
)
from llm_document_analysis.extract.parsers.base import Parser

if typing.TYPE_CHECKING:
    from docutils.nodes import Node
    from docutils.nodes import document as Document


class _Substitutor(SparseNodeVisitor):
    """Defines substitution of sphinx_text structures."""

    def __init__(
        self,
        document: "Document",
        table_parser_config: Dict[str, Any],
        table_renderer: Table.RendererFunc,
        lines: List[str],
    ):
        super().__init__(document)
        self.table_parser_config = table_parser_config
        self.table_renderer = table_renderer
        self.lines = list(enumerate(lines))

    def _substitute(self, lines: List[str], begin: int, end: int):
        indices = [x[0] if isinstance(x, tuple) else None for x in self.lines]
        try:
            b = indices.index(begin)
            e = indices.index(end)
            self.lines = self.lines[:b] + lines + self.lines[e:]
        except ValueError:
            raise ParserException("Couldn't substitute lines")

    def visit_table(self, node: "Node"):
        from docutils.core import publish_from_doctree
        from docutils.utils import new_document

        # Get line range to substitute
        nodes = node.findall()
        if self.table_renderer is None or not nodes:
            return
        nodes_with_lines = [node for node in nodes if node.line is not None]
        begin = min(nodes_with_lines, key=lambda x: x.line).line - 2
        end = max(
            map(
                lambda x: x.line + len(x.astext().split("\n")),
                nodes_with_lines,
            )
        )

        # Parse table
        parent = node.parent
        temp_document = new_document("")
        temp_document.append(node)
        table = Table.from_source(
            content=str(
                publish_from_doctree(temp_document, writer_name="html")
            ),
            table_format=Table.Format.HTML,
            table_parser_config=self.table_parser_config,
        )

        # Setup node back to the current document
        if parent:
            parent.setup_child(node)

        # Assign a line for substitution
        # Do not split by newlines to preserve format of the table
        line = self.table_renderer(table)
        self._substitute([line], begin, end)

    def get_lines(self):
        return [x[1] if isinstance(x, tuple) else x for x in self.lines]


class _Silencer(SparseNodeVisitor):
    def _visit_silent(self, node: "Node"):
        node.parent.children.remove(node)

    def visit_system_message(self, node: "Node"):
        self._visit_silent(node)

    def visit_problematic(self, node: "Node"):
        self._visit_silent(node)


class SphinxTestParser(
    Parser, source_type="sphinx_text", extensions=[Extension(text="txt")]
):
    """Sphinx text parser."""

    HEADER_TO_LEVEL = {
        "*": 0,
        "=": 1,
        "-": 2,
        "~": 3,
    }

    def __init__(
        self,
        table_format: Table.Format = Table.Format.MARKDOWN,
        table_parser_config: Dict[str, Any] = None,
        table_renderer_config: Dict[str, Any] = None,
    ):
        # Save table parser config
        self.table_parser_config = (
            table_parser_config if table_parser_config else {}
        )

        # Setup renderer
        self.table_renderer = (
            Table.get_table_renderer(table_format, table_renderer_config or {})
            if table_format
            else None
        )

    def _get_result(
        self, headings: List[str], lines: List[str]
    ) -> ParserResult:
        from docutils.core import publish_doctree
        from docutils.utils import Reporter, SystemMessage

        # Parse doctree
        try:
            document = publish_doctree(
                source="\n".join(lines),
                settings_overrides={
                    "report_level": Reporter.SEVERE_LEVEL + 1,
                    "warning_stream": False,
                },
            )

            # Remove `system_message` nodes
            document.walkabout(_Silencer(document))

            # Substitute lines
            substitutor = _Substitutor(
                document, self.table_parser_config, self.table_renderer, lines
            )
            document.walkabout(substitutor)

            return ParserResult(
                headings=headings,
                raw=" ".join(substitutor.get_lines()),
            )
        except SystemMessage as error:
            raise ParserException(str(error))

    def _prepare_content(self, raw: io.BufferedReader) -> Any:
        return raw.read().decode()

    def _scrap(self, content: Any) -> Iterator[ParserResult]:
        lines = content.split("\n")

        # Fix table headers: replace patterns |====|====| to +====+====+
        for i, line in enumerate(lines):
            if re.match(r"\s*(\|=+)+\|\s*", line):
                lines[i] = line.replace("|", "+")

        headers = {}
        prev_head = None
        for id, (line, next_line) in enumerate(zip(lines[:-1], lines[1:])):
            if len(line) == len(next_line) and len(set(next_line)) == 1:
                if prev_head is not None:
                    yield self._get_result(
                        headings=[
                            headers[i] for i in range(3) if i in headers
                        ],
                        lines=lines[prev_head + 3 : id - 1],
                    )
                prev_head = id
                if next_line[0] in self.HEADER_TO_LEVEL:
                    headers[self.HEADER_TO_LEVEL[next_line[0]]] = line
        if prev_head is not None:
            yield self._get_result(
                headings=[headers[i] for i in range(3) if i in headers],
                lines=lines[prev_head + 3 : len(lines)],
            )
        else:
            raise ParserException("No paragraphs found")
