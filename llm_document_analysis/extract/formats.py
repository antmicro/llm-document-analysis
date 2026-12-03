# Copyright (c) 2026 Antmicro <www.antmicro.com>
#
# SPDX-License-Identifier: Apache-2.0


"""
Module containing data formats used during extraction.
"""

import dataclasses
from io import StringIO
from typing import (
    TYPE_CHECKING,
    Any,
    Callable,
    Dict,
    List,
    Optional,
    Sequence,
    Union,
)

from pydantic import BaseModel

from llm_document_analysis.utils.enum import StrEnum

if TYPE_CHECKING:
    import pandas as pd

    from llm_document_analysis.utils.global_types import SourceTypes


@dataclasses.dataclass
class Document:
    """
    Container for paragraphs from a single file.

    Arguments
    ---------
    path : str
        Path to the source file
    source_type: SourceTypes
        Source type of the document
    entries : Sequence[Paragraph]
        List with objects representing paragraphs
    """

    path: str
    source_type: "SourceTypes"
    entries: "Sequence[Paragraph]"

    def to_stored(self, hash: str, in_context: bool) -> "StoredDocument":
        output = StoredDocument(
            path=self.path,
            source_type=self.source_type,
            entries=self.entries,
            hash=hash,
            in_context=in_context,
        )
        return output

    def __eq__(self, o):
        """Compares two documents."""
        return (
            self.path == o.path
            and self.source_type == o.source_type
            and tuple(self.entries) == tuple(o.entries)
        )


@dataclasses.dataclass
class StoredDocument(Document):
    """Document with ID and context flag."""

    hash: str = ""
    in_context: bool = False


class BBox(BaseModel):
    """Bounding box of a text region within a single page."""

    left: float
    top: float
    right: float
    bottom: float
    origin: str = "BOTTOMLEFT"


class Paragraph(BaseModel):
    """Collection of sentences and headings belonging to a single paragraph."""

    headings: "Sequence[str]"
    sentences: "Sequence[str]"
    page: Optional[int] = None
    bbox: Optional["BBox"] = None

    def format(self):
        return " ".join(self.sentences)

    def add_source(
        self,
        path: str,
        filename: str,
        doc_id: Optional[int] = None,
        par_id: Optional[int] = None,
    ) -> "SourcedParagraph":
        return SourcedParagraph(
            headings=self.headings,
            sentences=self.sentences,
            source=path,
            filename=filename,
            page=self.page,
            bbox=self.bbox,
            doc_id=doc_id,
            par_id=par_id,
        )

    def __eq__(self, o):
        """Compares two paragraphs."""
        return tuple(self.headings) == tuple(o.headings) and tuple(
            self.sentences
        ) == tuple(o.sentences)


class SourcedParagraph(Paragraph):
    """Paragraph with a path and name of its file."""

    source: str
    filename: str
    doc_id: Optional[int] = None
    par_id: Optional[int] = None


class RankedParagraph(SourcedParagraph):
    """
    Paragraph with relevance scores
    calculated with respect to the query and to the response.
    """

    query_score: float
    response_score: float

    @classmethod
    def from_sourced(
        cls,
        paragraph: SourcedParagraph,
        query_score: float,
        response_score: float,
    ) -> "RankedParagraph":
        return cls(
            source=paragraph.source,
            filename=paragraph.filename,
            doc_id=paragraph.doc_id,
            par_id=paragraph.par_id,
            headings=paragraph.headings,
            sentences=paragraph.sentences,
            page=paragraph.page,
            bbox=paragraph.bbox,
            query_score=query_score,
            response_score=response_score,
        )

    def to_dict(self):
        return {
            "headings": self.headings,
            "sentences": self.sentences,
            "source": self.source,
            "filename": self.filename,
            "page": self.page,
            "bbox": self.bbox.model_dump() if self.bbox else None,
            "query_score": float(self.query_score),
            "response_score": float(self.response_score),
        }

    def format_q_score(self):
        score = self.query_score * 100
        return f"query relation: {score:.2f}%"

    def format_r_score(self):
        score = self.response_score * 100
        return f"response relation: {score:.2f}%"


def build_references(
    paragraphs: Sequence[RankedParagraph],
    get_components: Callable[[int], List[str]],
) -> Dict[int, Dict[str, Any]]:
    """
    Groups ranked paragraphs into per-document references.

    Parameters
    ----------
    paragraphs : Sequence[RankedParagraph]
        Ranked paragraphs to build references from
    get_components : Callable[[int], List[str]]
        Callable returning the components for a given document ID

    Returns
    -------
    Dict[int, Dict[str, Any]]
        Mapping of document ID to its references and components
    """
    references: Dict[int, Dict[str, Any]] = {}
    for paragraph in sorted(
        paragraphs, key=lambda p: p.query_score, reverse=True
    ):
        reference = {
            "headings": paragraph.headings,
            "query_score": paragraph.query_score,
            "response_score": paragraph.response_score,
            "page": paragraph.page,
            "bbox": paragraph.bbox.model_dump() if paragraph.bbox else {},
        }
        if not paragraph.doc_id:
            continue
        elif paragraph.doc_id in references:
            references[paragraph.doc_id]["references"].append(reference)
        else:
            references[paragraph.doc_id] = {
                "name": paragraph.filename,
                "references": [reference],
                "components": get_components(paragraph.doc_id),
            }
    return references


class ParserResult(BaseModel):
    """
    Raw paragraph extracted by a parser.

    Arguments
    ---------
    headings : Sequence[str]
        List with headers of section, subsections and paragraph
    raw : str
        Text with paragraph content
    page : Optional[int]
        Page on which the first part of the paragraph starts.
        Only set by parsers that track page layout (e.g. PDF).
    bbox : Optional[BBox]
        Bounding box of the first part of the paragraph on its page.
        Only set by parsers that track page layout (e.g. PDF).
    """

    headings: Sequence[str]
    raw: str
    page: Optional[int] = None
    bbox: Optional["BBox"] = None


class ParserException(Exception):
    """Exception raised when parser fails to parse a file."""

    ...


class Extension(BaseModel):
    """Extension entry for parser registration."""

    text: str
    priority: int = 0


def _keys_to_str(d: Union[Dict, List, Any]) -> Union[Dict, List, Any]:
    """
    Transforms keys to strings.

    If the element is dictionary, it transforms all of the keys to
    strings and applies itself recursively on values.

    If the element is list, it applies itself recursively on each
    element in the list.

    In any other case, the input is returned.

    Parameters
    ----------
    d : Union[Dict, List, Any]
        Current element

    Returns
    -------
    Union[Dict, List, Any]
        Element with changed keys if needed
    """
    if isinstance(d, dict):
        return {str(k): _keys_to_str(v) for k, v in d.items()}
    elif isinstance(d, list):
        return [_keys_to_str(item) for item in d]
    return d


class Table:
    """Class representing tabular data."""

    class Format(StrEnum):
        """Supported formats of tables."""

        JSON = "json"
        HTML = "html"
        CSV = "csv"
        TOML = "toml"
        YAML = "yaml"
        MARKDOWN = "markdown"

    RendererFunc = Callable[[Format], str]

    def __init__(self, data: "pd.DataFrame"):
        """
        Creates table instance.

        Parameters
        ----------
        data : pd.DataFrame
            Pandas dataframe
        """
        self.data = data

    @classmethod
    def from_source(
        cls,
        content: str,
        table_format: Format,
        table_parser_config: Dict[str, Any] = {},
    ) -> "Optional[Table]":
        """
        Parses the content into a table.

        Parameters
        ----------
        content : str
            Content to parse
        table_format : Format
            Type of the table format, e.g. HTML
        table_parser_config : Dict[str, Any]
            Config of the table parser

        Returns
        -------
        Optional[Table]
            Table if parsing finishes successfully. Otherwise, None

        Raises
        ------
        ParserException
            Raised when the given table format is not supported
        """
        import pandas as pd
        import toml
        import yaml

        parser_mapping = {
            cls.Format.JSON: lambda x, y: pd.read_json(StringIO(x), **y),
            cls.Format.HTML: lambda x, y: next(
                iter(pd.read_html(StringIO(x)), **y), None
            ),
            cls.Format.CSV: lambda x, y: pd.read_csv(StringIO(x), **y),
            cls.Format.TOML: lambda x, y: pd.DataFrame(toml.loads(x, **y)),
            cls.Format.YAML: lambda x, y: pd.DataFrame(yaml.safe_load(x, **y)),
        }
        if parser := parser_mapping.get(table_format):
            try:
                return cls(parser(content, table_parser_config))
            except (pd.errors.ParserError, ValueError):
                pass
        else:
            msg = f"Unsupported format for parsing a table: {table_format}"
            raise ParserException(msg)

        return None

    @classmethod
    def from_source_batch(
        cls,
        content: str,
        table_format: Format,
        table_parser_config: Dict[str, Any] = {},
    ) -> List["Table"]:
        """
        Parses the content and creates a list of tables.

        If there are no tables or parsing failed, empty
        list is returned.

        Parameters
        ----------
        content : str
            Content to parse
        table_format : Format
            Type of the table format, e.g. HTML
        table_parser_config : Dict[str, Any]
            Config of the table parser

        Returns
        -------
        List[Table]
            Created list of tables

        Raises
        ------
        ParserException
            Raised when the given table format is not supported
        """
        import pandas as pd

        if table_format == Table.Format.HTML:
            try:
                content = StringIO(content)
                tables = pd.read_html(content, **table_parser_config)
                return [Table(data) for data in tables]
            except (ValueError, pd.errors.ParserError):
                # No tables found or parsing error
                return []
        msg = f"Unsupported format for parsing multiple tables: {table_format}"
        raise ParserException(msg)

    @classmethod
    def get_table_renderer(
        cls, table_format: Format, config: Dict = {}
    ) -> RendererFunc:
        """
        Creates table renderer.

        Parameters
        ----------
        table_format : Format
            Format of the table, e.g. HTML
        config : Dict
            Config of the renderer

        Returns
        -------
        RendererFunc
            Renderer function

        Raises
        ------
        ValueError
            Raised when the given table format is not supported
        """
        import toml
        import yaml

        if table_format == cls.Format.JSON:
            return lambda x: x.data.to_json(**config)
        elif table_format == cls.Format.HTML:
            return lambda x: x.data.to_html(**config)
        elif table_format == cls.Format.CSV:
            return lambda x: x.data.to_csv(**config)
        elif table_format == cls.Format.TOML:
            return lambda x: toml.dumps(
                _keys_to_str(x.data.to_dict()), **config
            )
        elif table_format == cls.Format.MARKDOWN:
            return lambda x: x.data.to_markdown(**config)
        elif table_format == cls.Format.YAML:
            return lambda x: yaml.dump(x.data.to_dict(), **config)
        msg = f"Unsupported format for table_rendering: {table_format}"
        raise ValueError(msg)
