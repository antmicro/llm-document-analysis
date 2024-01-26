# Copyright (c) 2026 Antmicro <www.antmicro.com>
#
# SPDX-License-Identifier: Apache-2.0


"""Module containing the base class for detector postprocessors."""

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, Iterable

if TYPE_CHECKING:
    from llm_document_analysis.layoutanalyzer.detector.base import Detection


class Postprocessor(ABC):
    """
    Base class for detector postprocessors.

    It should treat detections as immutable and only remove or rearrange them.
    """

    @abstractmethod
    def process(
        self, detections: "Iterable[Detection]"
    ) -> "Iterable[Detection]":
        """
        Post-processing implementation.

        Detections cannot be modified or created.

        Parameters
        ----------
        detections : Iterable[Detection]
            Input detections.

        Returns
        -------
        Iterable[Detection]
            Subsequence of input detections.
        """
        ...


__all__ = [
    "Postprocessor",
]
