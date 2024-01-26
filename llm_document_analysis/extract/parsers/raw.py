# Copyright (c) 2026 Antmicro <www.antmicro.com>
#
# SPDX-License-Identifier: Apache-2.0


"""
Parser for raw documents.
"""

import io
import re
from typing import Any, Iterator

from llm_document_analysis.extract.formats import Extension, ParserResult
from llm_document_analysis.extract.parsers.base import Parser


class RawParser(
    Parser, source_type="raw", extensions=[Extension(priority=1, text="txt")]
):
    """Raw parser."""

    # Two or more newlines
    SEPARATOR_PATTERN = r"\n{2,}"

    def __init__(self, single_paragraph: bool = True) -> None:
        super().__init__()
        self.single_paragraph = single_paragraph

    def _prepare_content(self, raw: io.BufferedReader) -> Any:
        return raw.read().decode()

    def _scrap(self, content: Any) -> Iterator[ParserResult]:
        if self.single_paragraph:
            yield ParserResult(raw=content, headings=[])
            content = ""

        for p in re.split(self.SEPARATOR_PATTERN, content):
            if p := p.strip():
                yield ParserResult(raw=p, headings=[])
