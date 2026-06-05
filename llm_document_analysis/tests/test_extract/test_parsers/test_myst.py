# Copyright (c) 2026 Antmicro <www.antmicro.com>
#
# SPDX-License-Identifier: Apache-2.0


"""
Module for testing `myst.py`.
"""

import io
from io import BufferedReader, BytesIO
from typing import List, Tuple
from unittest.mock import Mock, patch

import pytest
from markdown_it.token import Token
from pandas import DataFrame
from pandas.testing import assert_frame_equal

from llm_document_analysis.extract.formats import ParserResult, Table
from llm_document_analysis.extract.parsers.myst import MystParser


def table_samples() -> List[Tuple[str, Table]]:
    """
    Creates raw tables along with their parsed representations.

    Returns
    -------
    List[Tuple[str, Table]]
        A list of raw-parsed pairs
    """
    contents = [
        """\
| Header 1       | Header 2       |
| -------------- | -------------- |
| Content Cell 1 | Content Cell 3 |
| Content Cell 2 | Content Cell 4 |
""",
        """\
:::{table} Table caption
:widths: auto
:align: center

| Header 1       | Header 2       |
| -------------- | -------------- |
| Content Cell 1 | Content Cell 3 |
| Content Cell 2 | Content Cell 4 |
:::
""",
        """\
```{list-table} Data types supported by the Monitor
:header-rows: 1
:widths: 50 50
*   - Header 1
    - Header 2
*   - Content Cell 1
    - Content Cell 3
*   - Content Cell 2
    - Content Cell 4
```
""",
        """\
```{csv-table} Block types
:header-rows: 1
:delim: "|"

Header 1       | Header 2
Content Cell 1 | Content Cell 3
Content Cell 2 | Content Cell 4
```
""",
    ]

    # Wrap into paragraphs
    contents = [f"# Paragraph {i}\n{c}" for i, c in enumerate(contents)]
    expected = [
        Table(
            DataFrame(
                {
                    "Header 1": ["Content Cell 1", "Content Cell 2"],
                    "Header 2": ["Content Cell 3", "Content Cell 4"],
                }
            )
        )
    ] * 4

    return list(zip(contents, expected))


def str_to_buffer_reader(content: str) -> BufferedReader:
    """
    Converts string to a BufferedReader object.

    Parameters
    ----------
    content : str
        Input string

    Returns
    -------
    BufferedReader
        Created BufferedReader object
    """
    return BufferedReader(BytesIO(content.encode()))


class TestMystParser:
    """MyST parser tests."""

    @pytest.mark.parametrize(
        "tokens,should_trigger",
        [
            ([("colon_fence", "{csv-table}")], True),
            ([("colon_fence", "{list-table}")], True),
            ([("fence", "{csv-table}")], True),
            ([("fence", "{list-table}")], True),
            ([("table_open", ""), ("table_close", "")], True),
            ([("colon_fence", "{eval-rst}")], False),
            ([("colon_fence", "{code-block}")], False),
            ([("colon_fence", "")], False),
            ([("fence", "{eval-rst}")], False),
            ([("fence", "{code-block}")], False),
            ([("fence", "")], False),
            ([("bullet_list_open", "")], False),
            ([("table_close", "")], False),
        ],
    )
    def test_table_trigger(
        self, tokens: Tuple[List[Tuple[str, str]], bool], should_trigger: bool
    ):
        """
        Tests triggers of table parsing.

        Parameters
        ----------
        tokens : Tuple[List[Tuple[str, str]], bool]
            Input tokens
        should_trigger : bool
            Whether table parsing should trigger for the given tokens
        """
        parser = MystParser()
        parser._render_tokens_table = Mock()
        parser._render_tokens_table.return_value = "table"
        parser._get_result(
            headings=[],
            tokens=[
                Token(type=token[0], info=token[1], tag="", nesting=None)
                for token in tokens
            ],
        )
        if should_trigger:
            parser._render_tokens_table.assert_called_once()
        else:
            parser._render_tokens_table.assert_not_called()

    @pytest.mark.parametrize("content, expected", table_samples())
    @patch(
        "llm_document_analysis.extract.parsers.myst.Table.get_table_renderer"
    )  # noqa: E501
    def test_single_table_parsing(
        self,
        mock_get_table_renderer: Mock,
        content: str,
        expected: Table,
    ):
        """
        Tests whether parsed table is corresponding the expectations.

        Parameters
        ----------
        mock_get_table_renderer : Mock
            Function mock to get the parsed table
        content : str
            Raw table
        expected : Table
            Expected table
        """
        # Mock
        mock_renderer = Mock()
        mock_renderer.return_value = "table"
        mock_get_table_renderer.return_value = mock_renderer

        # Parse
        content = str_to_buffer_reader(content)
        parser = MystParser(table_format=Table.Format.MARKDOWN)
        list(parser(content))

        # Verify
        actual = mock_renderer.call_args.args[0]
        assert_frame_equal(actual.data, expected.data)

    @patch(
        "llm_document_analysis.extract.parsers.myst.Table.get_table_renderer"
    )  # noqa: E501
    def test_multiple_table_parsing(self, mock_get_table_renderer: Mock):
        """
        Tests whether parsed tables are corresponding the expectations.

        Parameters
        ----------
        mock_get_table_renderer : Mock
            Function mock to get the parsed table
        """
        # Mock
        mock_renderer = Mock()
        mock_renderer.return_value = "table"
        mock_get_table_renderer.return_value = mock_renderer

        # Parse
        contents, expected = zip(*table_samples())
        content = str_to_buffer_reader("\n\n".join(contents))
        parser = MystParser(table_format=Table.Format.MARKDOWN)
        list(parser(content))

        # Verify
        for call, expected in zip(mock_renderer.call_args_list, expected):
            actual = call.args[0]
            assert_frame_equal(actual.data, expected.data)


@pytest.fixture
def parser() -> MystParser:
    """Provide an initialized MyST parser."""
    p = MystParser()
    return p


def generate_file_stream(content: str = "") -> io.BufferedReader:
    """
    Provide an buffered reader to an MyST document.

    Parameters
    ----------
    content : str, optional
        Content of a file to be created, by default "".

    Returns
    -------
    io.BufferedReader
        Buffered reader with a given content.
    """
    return io.BufferedReader(io.BytesIO(content.encode()))


@pytest.mark.parametrize(
    "myst_input,expected",
    (
        (
            "# Heading without content",
            [],
        ),
        (
            "# Heading \n\nWith some content",
            [ParserResult(headings=["Heading"], raw="With some content")],
        ),
        (
            "# Heading 1\n\ncontent 1\n\n# Heading 2\n\ncontent 2",
            [
                ParserResult(headings=["Heading 1"], raw="content 1"),
                ParserResult(headings=["Heading 2"], raw="content 2"),
            ],
        ),
        (
            "# Heading 1\n\ncontent 1\n\n ## Heading 2\n\ncontent 2",
            [
                ParserResult(headings=["Heading 1"], raw="content 1"),
                ParserResult(
                    headings=["Heading 1", "Heading 2"], raw="content 2"
                ),
            ],
        ),
    ),
)
def test_parsing_simple_documents(
    myst_input: str, expected: list[ParserResult], parser
):
    """Tests if simple paragraphs are parsed correctly."""
    file = generate_file_stream(myst_input)
    output = list(parser(file))
    assert output == expected


def test_not_removing_myst_thing_similar_to_comments(parser):
    """
    Test if not comments but similar constructs are not extracted
    from the output.
    """
    myst_input = (
        "# Best software % this is not comment!\n\nBecause doesn't"
        " start from a newline"
    )

    expected = [
        ParserResult(
            headings=["Best software % this is not comment!"],
            raw="Because doesn't start from a newline",
        )
    ]

    file = generate_file_stream(myst_input)
    output = list(parser(file))
    assert output == expected


def test_headless_paragraph_yielding_none(parser):
    """
    Test if paragraphs without heading do not yield.

    Test if paragraphs without headings do not yield,
    which translates to empty list after calling
    `list()` constructor on parser's generator expression.
    """
    myst_input = "Beautiful description\n\nAnother paragraph"
    expected = []

    file = generate_file_stream(myst_input)
    output = list(parser(file))
    assert output == expected


@pytest.mark.parametrize(
    "myst_input,expected_output",
    (
        (
            "# Available hardware\n\n* PC x2 ",
            [ParserResult(headings=["Available hardware"], raw="* PC x2")],
        ),
        (
            "# Available hardware\n\n1. PC x2 ",
            [ParserResult(headings=["Available hardware"], raw="1. PC x2")],
        ),
        (
            "# Available hardware\n\n* PC x2\n* Computer monitor\n* Mouse",
            [
                ParserResult(
                    headings=["Available hardware"],
                    raw="* PC x2\n\n* Computer monitor\n\n* Mouse",
                )
            ],
        ),
        (
            "# Available hardware\n\n1. PC x2\n1. Computer monitor\n1. Mouse",
            [
                ParserResult(
                    headings=["Available hardware"],
                    raw="1. PC x2\n\n2. Computer monitor\n\n3. Mouse",
                )
            ],
        ),
        (
            "# Available hardware\n\n1. PC x2\n2. Computer monitor\n3. Mouse",
            [
                ParserResult(
                    headings=["Available hardware"],
                    raw="1. PC x2\n\n2. Computer monitor\n\n3. Mouse",
                )
            ],
        ),
    ),
)
def test_parsing_markdown_lists(
    myst_input: str, expected_output: list[ParserResult], parser
):
    """
    Test if parsing Markdown/MyST list of items works properly.
    """
    file = generate_file_stream(myst_input)
    output = list(parser(file))
    assert output == expected_output
