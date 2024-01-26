# Copyright (c) 2026 Antmicro <www.antmicro.com>
#
# SPDX-License-Identifier: Apache-2.0


"""
Module for testing `raw.py`.
"""

import io
from typing import List, Tuple

import pytest

from llm_document_analysis.extract.formats import ParserResult
from llm_document_analysis.extract.parsers import RawParser


@pytest.fixture()
def raw_content_with_parser_results() -> Tuple[str, List[ParserResult]]:
    """
    Returns raw document with its expected parsing with paragraphs split by
    newlines.

    Returns
    -------
    Tuple[str, List[ParserResult]]
        Content and its parsed representation
    """
    return (
        """\
The data flow is represented in the Figure %s with green blocks. The
input data flow is depicted using green arrows, and the output data
flow is depicted using grey arrows.

Firstly, the input and output data is loaded from dataset files and
processed. Later, since every model has its specific input
preprocessing and output postprocessing routines, the data is passed
to the ModelWrapper methods in order to apply modifications. During
inference testing, the data is sent to and from the target using
Protocol.

Lastly, since Runtimes also have their specific representations of
data, proper I/O processing is applied.""",
        [
            ParserResult(
                headings=[],
                raw="""\
The data flow is represented in the Figure %s with green blocks. The
input data flow is depicted using green arrows, and the output data
flow is depicted using grey arrows.""",
            ),
            ParserResult(
                headings=[],
                raw="""\
Firstly, the input and output data is loaded from dataset files and
processed. Later, since every model has its specific input
preprocessing and output postprocessing routines, the data is passed
to the ModelWrapper methods in order to apply modifications. During
inference testing, the data is sent to and from the target using
Protocol.""",
            ),
            ParserResult(
                headings=[],
                raw="""\
Lastly, since Runtimes also have their specific representations of
data, proper I/O processing is applied.""",
            ),
        ],
    )


def test_parse_valid(
    raw_content_with_parser_results: Tuple[str, List[ParserResult]]
):
    """
    Tests parsing of raw documents with paragraphs split by newlines.

    Parameters
    ----------
    raw_content_with_parser_results : Tuple[str, List[ParserResult]]
        Content with its parsed representation
    """
    content, results = raw_content_with_parser_results
    parser = RawParser(single_paragraph=False)
    file = io.BufferedReader(io.BytesIO(content.encode()))
    assert list(parser(file)) == results, "Wrong parsing"


def test_parse_single_paragraph_valid(
    raw_content_with_parser_results: Tuple[str, List[ParserResult]]
):
    """
    Tests parsing of raw documents with a big single paragraph.

    Parameters
    ----------
    raw_content_with_parser_results : Tuple[str, List[ParserResult]]
        Content with its parsed representation
    """
    content, _ = raw_content_with_parser_results
    expected = ParserResult(headings=[], raw=content)
    parser = RawParser(single_paragraph=True)
    file = io.BufferedReader(io.BytesIO(content.encode()))
    parsed = next(parser(file))
    assert parsed == expected, "Wrong parsing"


@pytest.mark.parametrize(
    "content",
    [
        "",
        "\n" "\n\n\n\n",
        "\n\n\n\n \n   \n \n   ",
        " \n",
    ],
)
def test_parse_invalid(content: str):
    """
    Tests parsing of empty documents.

    Expects no parser results.

    Parameters
    ----------
    content : str
        Content to parse
    """
    parser = RawParser(single_paragraph=False)
    file = io.BufferedReader(io.BytesIO(content.encode()))
    with pytest.raises(StopIteration):
        next(parser(file))
