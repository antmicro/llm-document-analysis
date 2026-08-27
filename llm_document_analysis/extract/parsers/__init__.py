# Copyright (c) 2026 Antmicro <www.antmicro.com>
#
# SPDX-License-Identifier: Apache-2.0


"""
Module containing all default parser functions.

Parsers are functions that receives file content, divides it
into paragraphs and returns as list or iterator of ExtractedParagraphData.
"""

import importlib

from .auto import AutoParser
from .base import Parser
from .html import HTMLParser
from .image import ImageParser
from .myst import MystParser
from .raw import RawParser
from .sphinx_text import SphinxTestParser

__all__ = [
    "AutoParser",
    "Parser",
    "HTMLParser",
    "MystParser",
    "RawParser",
    "SphinxTestParser",
    "ImageParser",
]

if importlib.util.find_spec("detectron2"):
    from .pdf import PDFParser  # noqa: F401

    __all__.append("PDFParser")
