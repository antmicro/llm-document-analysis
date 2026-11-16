# Copyright (c) 2026 Antmicro <www.antmicro.com>
#
# SPDX-License-Identifier: Apache-2.0


"""
Module for testing `pdf.py`.
"""

from typing import List, Optional, Tuple

from llm_document_analysis.extract.formats import BBox
from llm_document_analysis.extract.parsers.pdf import PDFParser


def _location(page: int) -> Tuple[int, BBox]:
    """Builds a location with a dummy bounding box."""
    return (page, BBox(left=0, top=0, right=1, bottom=1))


def test_normalize_strips_backslash_escapes():
    """Test that markdown backslash escapes are removed."""
    assert (
        PDFParser._normalize("FIFO\\_ENTRIES\\_L contains the data")
        == "FIFO_ENTRIES_L contains the data"
    )


def test_normalize_unescapes_html_entities():
    """Test that HTML entities are unescaped."""
    assert PDFParser._normalize("R&amp;D section") == "R&D section"


def test_normalize_removes_markdown_and_collapses_whitespace():
    """Test that markdown syntax is removed and whitespace collapsed."""
    assert (
        PDFParser._normalize("# Header\n\nsome   text *emph* | pipe")
        == "Header some text emph pipe"
    )


def test_fill_missing_locations():
    """Test that missing locations are filled from the preceding one."""
    locations: List[Optional[Tuple[int, BBox]]] = [
        None,
        _location(1),
        None,
        None,
        _location(5),
        None,
    ]
    assert PDFParser._fill_missing_locations(locations) == [
        None,
        _location(1),
        _location(1),
        _location(1),
        _location(5),
        _location(5),
    ]


def test_fill_missing_locations_no_locations():
    """Test that a list without locations is unchanged."""
    assert PDFParser._fill_missing_locations([None, None]) == [None, None]
    assert PDFParser._fill_missing_locations([]) == []
