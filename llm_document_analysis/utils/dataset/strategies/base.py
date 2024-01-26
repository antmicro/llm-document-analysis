# Copyright (c) 2026 Antmicro <www.antmicro.com>
#
# SPDX-License-Identifier: Apache-2.0


"""Module containing base classes for dataset entry and strategy."""

from abc import ABC, abstractmethod
from typing import Any, Dict, Iterator, List, Union


class DatasetEntry(ABC):
    """
    Entity of the dataset.
    """

    ...


class Strategy(ABC):
    """Abstract strategy for dataset parsing."""

    @abstractmethod
    def __call__(
        self, content: Union[Dict[str, Any], List[Any]]
    ) -> Iterator[DatasetEntry]:
        ...
