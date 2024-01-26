# Copyright (c) 2026 Antmicro <www.antmicro.com>
#
# SPDX-License-Identifier: Apache-2.0


"""Module with tests for the Microsoft Power Point presentation parser."""

from importlib.abc import Traversable
from importlib.resources import files

import pytest

import llm_document_analysis.tests.test_extract.test_parsers as test_parser_dir  # noqa: E501
from llm_document_analysis.extract.parsers.office import OfficeParser
from llm_document_analysis.tests.test_extract.test_parsers.test_docx import (
    generate_markdown_table,
)


@pytest.fixture
def pptx_parser() -> OfficeParser:
    """Fixture providing an instance of OfficeParser."""
    return OfficeParser()


@pytest.fixture
def simple_presentation() -> Traversable:
    """
    Fixture providing a ground-truth for a simple presentation.
    """
    return files(test_parser_dir) / "simple.pptx"


@pytest.fixture
def complex_presentation() -> Traversable:
    """
    Fixture providing a ground-truth for a complex presentation containing
    multiple slides, formatted text, and a table.
    """
    return files(test_parser_dir) / "complex.pptx"


def test_parsing_simple_presentation(pptx_parser, simple_presentation):
    """Test if a simple presentation parsing works as expected."""
    result_iterator = pptx_parser(simple_presentation)

    # The first slide.
    result = next(result_iterator)
    expected_title = "# Title"
    assert (
        result.headings[0] == expected_title
    ), "Mismatch between the actual presentation title and the expected one."

    # The second slide.
    result = next(result_iterator)
    expected_title = "# Slide 1"
    assert result.headings[0] == expected_title, (
        "Mismatch between the actual title of the second slide "
        "and the expected one."
    )
    expected_text = "Unique text."
    assert (
        expected_text in result.raw
    ), "A text element is missing in the presentation."


def test_parsing_complex_presentation(pptx_parser, complex_presentation):
    """Test if a complex presentation gets parsed properly."""
    expected_table = generate_markdown_table(
        rows=[
            ["header1", "header2"],
            ["row11", "row12"],
        ]
    )
    expected_content = [
        ("Test", ""),
        ("A", "abc"),  # The markitdown parser skips text formatting.
        ("B", "abc"),
        ("C", expected_table),
    ]

    result_iterator = pptx_parser(complex_presentation)
    for expected_slide in expected_content:
        actual_slide = next(result_iterator)
        assert (
            actual_slide.headings[0] == f"# {expected_slide[0]}"
        ), "A title of a parsed slide is different than expected."
        assert (
            expected_slide[1] in actual_slide.raw
        ), "Content of a parsed slide is missing."
