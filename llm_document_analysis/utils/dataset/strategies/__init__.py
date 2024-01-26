# Copyright (c) 2026 Antmicro <www.antmicro.com>
#
# SPDX-License-Identifier: Apache-2.0


"""Module containing all dataset loading strategies."""

from .base import DatasetEntry, Strategy
from .questions import (
    QuestionAnswer,
    SimpleQuestionStrategy,
    SourceQuestionAnswer,
    SourceRegex,
    SourceRegexRecursive,
)
from .tables import TableEntry, TableExtraction, TableQuestionAnswer

__all__ = [
    "DatasetEntry",
    "Strategy",
    "QuestionAnswer",
    "SimpleQuestionStrategy",
    "SourceQuestionAnswer",
    "SourceRegex",
    "SourceRegexRecursive",
    "TableEntry",
    "TableExtraction",
    "TableQuestionAnswer",
]
