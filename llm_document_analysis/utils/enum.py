# Copyright (c) 2026 Antmicro <www.antmicro.com>
#
# SPDX-License-Identifier: Apache-2.0


"""
Module containing utility for StrEnum creation.
"""

from enum import Enum
from typing import List, Type


class StrEnum(str, Enum):
    """
    str-based Enum instance.
    """

    pass


def enum_from_list(values: List[str], name: str) -> Type[StrEnum]:
    """
    Dynamically creates Enum from given values.

    Parameters
    ----------
    values : List[str]
        Enum values
    name : str
        Name of the Enum

    Returns
    -------
    Type[StrEnum]
        Created Enum type
    """
    return StrEnum(name, dict(map(lambda x: (x.upper(), x), values)))
