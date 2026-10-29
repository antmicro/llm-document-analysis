# Copyright (c) 2026 Antmicro <www.antmicro.com>
#
# SPDX-License-Identifier: Apache-2.0


"""Module containing a base class for parsers."""
import inspect
import io
import os
from abc import ABC, abstractmethod
from collections import defaultdict
from queue import PriorityQueue
from typing import Any, Dict, Iterable, Iterator, List, Optional

from llm_document_analysis.config import Config, Configurable
from llm_document_analysis.extract.formats import Extension, ParserResult

FileOrPath = str | os.PathLike[str] | io.BufferedReader


class Parser(Configurable, ABC):
    """Base class for scrappers."""

    AUTO = "auto"
    DEFAULT = "default"
    ORDER = "order"

    source_type = None
    _default = None
    _types = {}
    _extensions = defaultdict(PriorityQueue)

    def __init_subclass__(
        cls,
        source_type: str,
        extensions: List[Extension] = None,
        default: bool = False,
    ) -> None:
        """Registers implemented parsers."""
        if source_type in cls._types:
            raise ValueError(f"Scrapper '{source_type}' already exists")

        cls._types[source_type] = cls
        cls.source_type = source_type

        # Register extensions
        if extensions:
            # Ensure no repetitions for the same extension
            if len(extensions) != len(set(map(lambda x: x.text, extensions))):
                msg = f"Repetitive registration of extension for the parser {source_type}"  # noqa: E501
                raise ValueError(msg)

            for extension in extensions:
                cls._extensions[extension.text].put(
                    (extension.priority, source_type)
                )

        if default:
            Parser._default = source_type
        super().__init_subclass__()

    def __call__(self, file: FileOrPath) -> Iterator[ParserResult]:
        """Reads, prepares and scraps the provided file."""
        raw = self._try_read(file)
        content = self._prepare_content(raw)
        yield from self._scrap(content)

    @classmethod
    def get(
        cls, source_type: str, config: Optional[Config] = None
    ) -> "Parser":
        parser_cls = cls._get(source_type)
        if source_type == cls.AUTO:
            config_order = (
                config.get(parser_cls).get(cls.ORDER, {}) if config else {}
            )
            extensions = config_order.keys() | cls._extensions.keys()

            # Custom order
            parser_kwargs = {
                "order": {
                    ext: config_order[ext]
                    if ext in config_order
                    else list(map(lambda x: x[1], cls._extensions[ext].queue))
                    for ext in extensions
                },
                "parsers_kwargs": {
                    t: cls._get_kwargs(parser_cls, config)
                    for t, parser_cls in cls._types.items()
                    if t != cls.AUTO
                },
            }
        else:
            parser_kwargs = cls._get_kwargs(parser_cls, config)
        return parser_cls(**parser_kwargs)

    @staticmethod
    def _get_kwargs(
        parser_cls: type["Parser"], config: Optional[Config]
    ) -> dict:
        if config is None:
            return {}
        kwargs = config.get(parser_cls)
        if "config" in inspect.signature(parser_cls).parameters:
            kwargs = kwargs | {"config": config}
        return kwargs

    @classmethod
    def _get(cls, source_type: str):
        if parser := cls._types.get(source_type):
            return parser
        raise ValueError(f"Scrapper '{source_type}' doesn't exist")

    @classmethod
    def get_default(cls, config: Config) -> Optional[str]:
        if default := config.get(cls.AUTO).get(cls.DEFAULT):
            return default
        if default := cls._default:
            return default

    @classmethod
    def get_extension_mapping(
        cls, config: Config = None, single: bool = False
    ) -> Dict[str, List[str]]:
        config_order = (
            config.get(cls._get(cls.AUTO)).get(cls.ORDER, {}) if config else {}
        )
        static_order = {
            k: list(map(lambda x: x[1], v.queue))
            for k, v in cls._extensions.items()
        }
        # Merge dicts with `config_order` having higher priority
        merged_mapping = static_order | config_order
        return merged_mapping

    @classmethod
    def list_types(cls) -> "Iterable[str]":
        return list(cls._types.keys())

    @classmethod
    def config_name(cls) -> str:
        if cls.source_type is None:
            return "parsers"

        return cls.source_type

    def _try_read(self, file: FileOrPath) -> io.BufferedReader:
        if any([isinstance(file, t) for t in [os.PathLike, str]]):
            return open(file, "rb")

        if isinstance(file, io.BufferedReader):
            return file

        raise ValueError("Invalid file")

    @abstractmethod
    def _prepare_content(self, raw: io.BufferedReader) -> Any:
        """
        Load the document from the file object.

        Parameters
        ----------
        raw : io.BufferedReader
            Document file object.

        Returns
        -------
        Any
            Document loaded into a parser friendly format.
        """
        ...

    @abstractmethod
    def _scrap(self, content: Any) -> Iterator[ParserResult]:
        """
        Parse the document.

        Parameters
        ----------
        content : Any
            Document loaded using `_prepare_content`

        Returns
        -------
        Iterator[ParserResult]
            Text chunks returned by the parser.
        """
        ...
