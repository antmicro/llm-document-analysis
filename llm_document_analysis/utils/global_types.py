# Copyright (c) 2026 Antmicro <www.antmicro.com>
#
# SPDX-License-Identifier: Apache-2.0


"""
Module for storing types.
"""

from llm_document_analysis.chat.llms.model_registry import get_model_names
from llm_document_analysis.extract.parsers import Parser
from llm_document_analysis.utils.enum import enum_from_list

SourceTypes = enum_from_list(Parser.list_types(), "SourceType")
ModelNames = enum_from_list(get_model_names(), "ModelName")
