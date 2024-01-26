# Copyright (c) 2026 Antmicro <www.antmicro.com>
#
# SPDX-License-Identifier: Apache-2.0


"""Module containing detections without a matching detector."""

from llm_document_analysis.layoutanalyzer.detector.base import Detection


class TextBoxDetection(Detection):
    """Text box detection."""

    ...


class TitleDetection(Detection):
    """Title detection."""

    ...


class ListDetection(Detection):
    """List detection."""

    ...


class FigureDetection(Detection):
    """Figure detection."""

    ...


__all__ = [
    "TextBoxDetection",
    "TitleDetection",
    "ListDetection",
    "FigureDetection",
]
