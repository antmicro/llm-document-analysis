# Copyright (c) 2026 Antmicro <www.antmicro.com>
#
# SPDX-License-Identifier: Apache-2.0


"""
Module with abstract class definition for encoder model.
"""

from abc import ABC, abstractmethod
from typing import Iterable, Union

from llm_document_analysis import config


class Encoder(config.Configurable, ABC):
    """
    Abstract class representing encoder model.
    """

    @abstractmethod
    def encode(self, content: Union[Iterable[str], str]):
        """
        Encodes the given content.

        Parameters
        ----------
        content : Union[Iterable[str], str]
            Given content to encode
        """
        ...

    @abstractmethod
    def load(self):
        """Loads the model."""
        ...

    @abstractmethod
    def unload(self):
        """Unloads the model."""
        ...
