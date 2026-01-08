# Copyright (c) 2026 Antmicro <www.antmicro.com>
#
# SPDX-License-Identifier: Apache-2.0


"""
Module for scrapper autodetection.
"""

import io
from os import PathLike
from pathlib import Path
from typing import Any, Dict, Iterator, List

from llm_document_analysis.extract.formats import ParserException, ParserResult
from llm_document_analysis.extract.parsers.base import FileOrPath, Parser
from llm_document_analysis.utils.logger import Logger


class AutoParser(Parser, source_type=Parser.AUTO, default=True):
    """Parser for autodetection."""

    def __init__(
        self, order: Dict[str, List[str]], parsers_kwargs: Dict[str, Dict]
    ):
        self.order = order
        self.parsers_kwargs = parsers_kwargs
        self.source_type = super().source_type

    def _prepare_content(self, raw: io.BufferedReader) -> Any:
        return raw

    def _scrap(self, content: Any) -> Iterator[ParserResult]:
        path, content = content

        # Detect file extension
        file_extension = Path(path).suffix.removeprefix(".")
        if file_extension not in self.order:
            msg = f"Could not detect a parser for '{file_extension}' extension"
            raise ParserException(msg)
        order = self.order[file_extension]

        # Go through available parsers for a given file extension
        for i, source_type in enumerate(order):
            # Create parser
            parser_cls = self._get(source_type)
            kwargs = self.parsers_kwargs.get(source_type, {})
            parser = parser_cls(**kwargs)

            try:
                # Collect results
                results = []
                if source_type == "pdf":
                    for result in parser(path):
                        if raw := result.raw.strip():
                            result.raw = raw
                            results.append(result)
                else:
                    for result in parser(content):
                        if raw := result.raw.strip():
                            result.raw = raw
                            results.append(result)

                # Don't allow empty document
                if not results:
                    raise ParserException("Empty document")

                # Yield after successful scraping
                self.source_type = source_type
                yield from results
                return
            except ParserException:
                pass

            # Switch to the next if didn't succeed
            msg = f"Couldn't parse {path} with '{source_type}' scrapper"
            if i < len(order) - 1:
                msg += f", trying '{order[i + 1]}'"
            Logger.info(msg)
            content.seek(0)

        # None of available parsers worked
        msg = f"Could not detect a scrapper for the document: {path}"
        raise ParserException(msg)

    def __call__(self, file: FileOrPath) -> Iterator[ParserResult]:
        if not isinstance(file, (str, PathLike)):
            msg = "Could not detect scrapper without a filename"
            raise ParserException(msg)
        raw = self._try_read(file)
        yield from self._scrap((file, raw))
