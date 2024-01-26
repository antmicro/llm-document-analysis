# Copyright (c) 2026 Antmicro <www.antmicro.com>
#
# SPDX-License-Identifier: Apache-2.0


"""Module containing HTML parsers."""
import io
import re
from typing import Any, Dict, Iterator, List, Tuple

from llm_document_analysis.extract.formats import (
    Extension,
    ParserResult,
    Table,
)
from llm_document_analysis.extract.parsers.base import Parser
from llm_document_analysis.utils.enum import StrEnum


class HTMLParser(
    Parser, source_type="html", extensions=[Extension(text="html")]
):
    """Inscriptis based HTML scrapper."""

    class _Annotation(StrEnum):
        HEADING = "heading"
        CODE = "code"
        TABLE = "table"
        LIST = "list"
        H1 = "h1"
        H2 = "h2"
        H3 = "h3"
        RAW = "raw"

    ANNOTATION_RULES = {
        "h1": [_Annotation.HEADING, _Annotation.H1],
        "h2": [_Annotation.HEADING, _Annotation.H2],
        "h3": [_Annotation.HEADING, _Annotation.H3],
        "pre": [_Annotation.CODE],
        "table": [_Annotation.TABLE],
        "ul": [_Annotation.LIST],
        "ol": [_Annotation.LIST],
        "p": [_Annotation.RAW],
    }

    HEADER_TO_LEVEL = {
        _Annotation.H1: 0,
        _Annotation.H2: 1,
        _Annotation.H3: 2,
    }

    Label = Tuple[int, int, _Annotation]

    def __init__(
        self,
        table_format: str = None,
        table_parser_config: Dict[str, Any] = None,
        table_renderer_config: Dict[str, Any] = None,
    ):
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
    def _annotate_raw(cls, tag_labels: List[Label]) -> Iterator[Label]:
        prev_end = None
        for i, label in enumerate(tag_labels):
            if i > 0:
                curr_begin = label[0]
                if curr_begin > prev_end:
                    yield (prev_end, curr_begin, cls._Annotation.RAW)
                    prev_end = curr_begin
            prev_end = label[1]
            yield label

    def _prepare_content(self, raw: io.BufferedReader) -> Any:
        return raw.read().decode()

    def _scrap(self, content: Any) -> Iterator[ParserResult]:
        from inscriptis import get_annotated_text
        from inscriptis.model.config import ParserConfig

        cfg = ParserConfig(annotation_rules=self.ANNOTATION_RULES)
        out = get_annotated_text(content, cfg)
        text, tag_labels = out["text"], out["label"]

        labels = list(self._annotate_raw(tag_labels))
        tables = Table.from_source_batch(
            content, Table.Format.HTML, self.table_parser_config
        )[::-1]
        headings = [None] * len(self.HEADER_TO_LEVEL)
        prev_head_level = None
        current_paragraph = []

        def remove_indentation(text: str) -> str:
            lines = text.splitlines()
            for i, line in enumerate(lines):
                lines[i] = re.sub(r"^\s*", "", line).strip()
            return "\n".join(lines)

        def get_result():
            h = [heading for heading in headings if heading]
            raw_parts = []
            for b, e, ann_type in current_paragraph:
                if (
                    ann_type == self._Annotation.TABLE
                    and self.table_renderer
                    and tables
                ):
                    rendered = "\n" + self.table_renderer(tables.pop())
                    rendered = remove_indentation(rendered)
                    raw_parts.append(rendered if rendered else text[b:e])
                elif ann_type != self._Annotation.HEADING:
                    raw_parts.append(text[b:e])
            raw = "".join(raw_parts).strip()

            # Remove indentation for ul, ol elements
            raw = remove_indentation(raw)
            return ParserResult(raw=raw, headings=h)

        for b, e, ann_type in labels:
            if ann_type in self.HEADER_TO_LEVEL:
                heading_name = text[b:e].strip()
                if heading_name:
                    if (
                        prev_head_level is not None
                        and self.HEADER_TO_LEVEL[ann_type] <= prev_head_level
                    ):
                        if pr := get_result():
                            yield pr
                        current_paragraph = []
                    prev_head_level = self.HEADER_TO_LEVEL[ann_type]
                    for i in range(
                        self.HEADER_TO_LEVEL[ann_type] + 1,
                        len(self.HEADER_TO_LEVEL),
                    ):
                        headings[i] = None
                    headings[self.HEADER_TO_LEVEL[ann_type]] = heading_name
            else:
                current_paragraph.append((b, e, ann_type))

        if current_paragraph:
            if pr := get_result():
                yield pr
