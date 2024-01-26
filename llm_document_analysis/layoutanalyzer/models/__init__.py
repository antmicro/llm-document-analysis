# Copyright (c) 2026 Antmicro <www.antmicro.com>
#
# SPDX-License-Identifier: Apache-2.0


"""Module containing document layout detection models."""
import importlib

__all__ = []

if importlib.find_loader("detectron2"):
    __all__.append("DiTModel")
    from llm_document_analysis.layoutanalyzer.models.dit.model import (
        DiTModel,  # noqa: F401
    )
