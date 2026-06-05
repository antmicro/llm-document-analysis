# Copyright (c) 2026 Antmicro <www.antmicro.com>
#
# SPDX-License-Identifier: Apache-2.0


"""Module with tests for the HTML parser."""

import io

import pytest

from llm_document_analysis.extract.formats import ParserResult
from llm_document_analysis.extract.parsers.html import HTMLParser


@pytest.fixture
def parser() -> HTMLParser:
    """Provide an initialized HTML parser."""
    p = HTMLParser()
    return p


def generate_file_stream(content: str = "") -> io.BufferedReader:
    """
    Provide an buffered reader to an HTML document.

    Parameters
    ----------
    content : str, optional
        Content of a file to be created, by default "".
        If left blank, it will be filled with a content.

    Returns
    -------
    io.BufferedReader
        Buffered reader with a given content.
    """
    if not content:
        content = "<h1>Hello, world!</h1><p>This is content!</p>"

    html_code = f"""
        <html>
        <head>
            <title>Example page</title>
        </head>
        <body>
            {content}
        </body>
        </html>
    """
    return io.BufferedReader(io.BytesIO(html_code.encode()))


@pytest.mark.parametrize(
    "html_input,expected_output",
    [
        (
            "",
            ParserResult(
                headings=["Hello, world!"],
                raw="This is content!",
            ),
        ),
    ],
)
def test_parsing_single_paragraph(
    html_input: str, expected_output: ParserResult, parser
):
    """Test if parsing simple HTML yield expected result."""
    result = parser(file=generate_file_stream(html_input))

    assert next(result) == expected_output, "Parser yielded wrong content."


@pytest.mark.parametrize(
    "html_input,expected_outputs",
    [
        (
            (
                "<h1>Hello, world!</h1><p>This is content!</p><h1>Another "
                "paragraph</h1><p>Another content</p>"
            ),
            [
                ParserResult(
                    headings=["Hello, world!"], raw="This is content!"
                ),
                ParserResult(
                    headings=["Another paragraph"], raw="Another content"
                ),
            ],
        ),
        (
            "<h1>Hi</h1><p>First</p><p>Second</p><p>Third</p>",
            [ParserResult(headings=["Hi"], raw="First\n\nSecond\n\nThird")],
        ),
        (
            "<h1>Parent</h1><p>parent</p><h2>Child</h2><p>child</p><h1>Parent2</h1><p>parent2</p>",
            [
                ParserResult(
                    headings=["Parent", "Child"], raw="parent\n\nchild"
                ),
                ParserResult(headings=["Parent2"], raw="parent2"),
            ],
        ),
    ],
)
def test_parsing_multiparagraph_document(
    html_input: str, expected_outputs: list[ParserResult], parser
):
    """Test if a document with multiple paragraphs is parsed as expected."""
    iterator = parser(generate_file_stream(html_input))
    results = list(iterator)
    assert results == expected_outputs


@pytest.mark.parametrize(
    "html_input,expected_outputs",
    (
        (
            "<h1>unordered list</h1><ul><li>item1</li></ul>",
            [ParserResult(headings=["unordered list"], raw="* item1")],
        ),
        (
            (
                "<h1>unordered list</h1><ul><li>item1</li><li>item2</li>"
                "<li>item3</li></ul>"
            ),
            [
                ParserResult(
                    headings=["unordered list"],
                    raw="* item1\n* item2\n* item3",
                )
            ],
        ),
        (
            "<h1>ordered list</h1><ol><li>item1</li></ol>",
            [ParserResult(headings=["ordered list"], raw="1. item1")],
        ),
        (
            (
                "<h1>ordered list</h1><ol><li>item1</li><li>item2</li>"
                "<li>item3</li></ol>"
            ),
            [
                ParserResult(
                    headings=["ordered list"],
                    raw="1. item1\n2. item2\n3. item3",
                )
            ],
        ),
    ),
)
def test_parsing_lists(
    html_input: str, expected_outputs: list[ParserResult], parser
):
    """
    Test if a document containing ordered or unordered list is parsed
    correctly.
    """
    iterator = parser(generate_file_stream(html_input))
    results = list(iterator)
    assert results == expected_outputs


@pytest.mark.parametrize(
    "html_input,expected_outputs",
    (
        (
            "<h1>Empty table</h1><table></table>",
            [ParserResult(headings=["Empty table"], raw="")],
        ),
        (
            (
                "<h1>Table 2x1</h1><table><tr><td>Cell 1,1</td></tr><tr>"
                "<td>Cell 2,1</td></tr></table>"
            ),
            [ParserResult(headings=["Table 2x1"], raw="Cell 1,1\nCell 2,1")],
        ),
        (
            (
                "<h1>Table 1x2</h1><table><tr><td>Cell 1,1</td><td>Cell 1,2"
                "</td></tr></table>"
            ),
            [ParserResult(headings=["Table 1x2"], raw="Cell 1,1  Cell 1,2")],
        ),
        (
            (
                "<h1>Table 2x2</h1><table><tr><td>Cell 1,1</td>"
                "<td>Cell 1,2</td></tr><tr><td>Cell 2,1</td>"
                "<td>Cell 2,2</td></tr></table>"
            ),
            [
                ParserResult(
                    headings=["Table 2x2"],
                    raw="Cell 1,1  Cell 1,2\nCell 2,1  Cell 2,2",
                )
            ],
        ),
    ),
)
def test_parsing_tables(
    html_input: str, expected_outputs: list[ParserResult], parser
):
    """Test if a document with a table is parsed as expected."""
    iterator = parser(generate_file_stream(html_input))
    results = list(iterator)
    assert results == expected_outputs


@pytest.mark.parametrize(
    "html_input,expected_outputs",
    (
        # table + text
        (
            (
                "<h1>Table and text</h1><table><tr></tr><td>Cell 1,1"
                "</td></table><p>The above table is 1x1.</p>"
            ),
            [
                ParserResult(
                    headings=["Table and text"],
                    raw="Cell 1,1\n\n\nThe above table is 1x1.",
                )
            ],
        ),
        # list + text
        (
            (
                "<h3>Grocery list</h3><ol><li>onion</li><li>tomato</li><li>"
                "water</li></ol><p>If anything is missing, purchase"
                " a replacement.</p>"
            ),
            [
                ParserResult(
                    headings=["Grocery list"],
                    raw=(
                        "1. onion\n2. tomato\n3. water\n\n"
                        "If anything is missing, purchase a replacement."
                    ),
                )
            ],
        ),
        # list + table
        (
            (
                "<h2>Requirements</h2>"
                "<table><tr><td>Kenning</td></tr><tr><td>PyTorch >= 2.0</td>"
                "</tr><tr><td>NumPy == 3.2</td></tr><tr><td>pytest "
                "(optionally)</td></tr></table>"
                "<h1>Features</h1>"
                "<ul><li>model training</li><li>inference</li></ul>"
            ),
            [
                ParserResult(
                    headings=["Requirements"],
                    raw=(
                        "Kenning\nPyTorch >= 2.0\nNumPy == 3.2\npytest "
                        "(optionally)"
                    ),
                ),
                ParserResult(
                    headings=["Features"],
                    raw=("* model training\n* inference"),
                ),
            ],
        ),
        # list + table + text
        (
            (
                "<h1>Letters</h1>"
                "<ol><li>A</li><li>B</li><li>C</li></ol>"
                "<h2>More letters</h2>"
                "<table><tr><td>D</td><td>E</td><td>F</td></tr></table>"
                "<p>Open Source is cool!</p>"
            ),
            [
                ParserResult(
                    headings=["Letters", "More letters"],
                    raw=(
                        "1. A\n2. B\n3. C\nD  E  F\n\n\nOpen Source is cool!"
                    ),
                ),
            ],
        ),
    ),
)
def test_parsing_complex_cases(
    html_input: str, expected_outputs: list[ParserResult], parser
):
    """
    Test if more complex cases such as a mixture of lists, tables,
    text paragraphs is handled, as one would expect.
    """
    iterator = parser(generate_file_stream(html_input))
    results = list(iterator)
    assert results == expected_outputs
