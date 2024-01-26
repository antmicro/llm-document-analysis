# Copyright (c) 2026 Antmicro <www.antmicro.com>
#
# SPDX-License-Identifier: Apache-2.0


"""
Module with abstract class definition for reranker model.
"""

from abc import ABC, abstractmethod
from typing import Sequence

from llm_document_analysis import config


class Reranker(config.Configurable, ABC):
    """
    Abstract class representing reranker model.
    """

    @abstractmethod
    def score(self, pairs: Sequence[tuple[str, str]]) -> Sequence[float]:
        """
        Scores the pairs of strings - how similar they are.

        Parameters
        ----------
        pairs : Sequence[tuple[str, str]]
            Sequence with pairs of string to compare

        Returns
        -------
        Sequence[float]
            Sequence with scores
        """
        ...

    @abstractmethod
    def load(self):
        """Load the model."""
        ...

    @abstractmethod
    def unload(self):
        """Unload the model."""
        ...
