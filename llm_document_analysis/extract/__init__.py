# Copyright (c) 2026 Antmicro <www.antmicro.com>
#
# SPDX-License-Identifier: Apache-2.0


"""
Module containing utilities for extracting files content and processing it.
"""

from importlib import import_module
from pathlib import Path

# Get all files in parser module for automatic import
source_types = list(
    filter(
        lambda name: not name.startswith("__"),
        map(
            lambda path: path.with_suffix("").name,
            ((Path(__file__).parent) / "parsers").glob("*.py"),
        ),
    )
)

# Import/register parsers
for source_type in source_types:
    import_module(f"llm_document_analysis.extract.parsers.{source_type}")
