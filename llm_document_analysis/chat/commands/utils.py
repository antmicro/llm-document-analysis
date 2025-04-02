# Copyright (c) 2026 Antmicro <www.antmicro.com>
#
# SPDX-License-Identifier: Apache-2.0


"""
Module containing auxiliary code for command handling.
"""

from typing import List

from typer import BadParameter, Option


class Indices:
    """
    Type to prevent typer from wrapping indices into another list.
    """

    def __init__(self, indices: List[int]):
        self.indices = indices

    def __iter__(self):
        """
        Iterates over parsed indices.
        """
        return iter(self.indices)

    def __bool__(self) -> bool:
        """
        Overrides bool magic function.

        Returns
        -------
        bool
            True if parsed indices are non-empty
        """
        return bool(self.indices)

    @classmethod
    def parse(cls, value: str) -> "Indices":
        """
        Parses comma-separated list of integers.

        Parameters
        ----------
        value : str
            Passed parameter value

        Returns
        -------
        Indices
            Created instance

        Raises
        ------
        BadParameter
            Raised when the function fails to parse the string
        """
        try:
            return cls(list(map(int, value.split(","))))
        except ValueError as ex:
            raise BadParameter(f"Invalid parameter: {str(ex)}")


indices_option = Option(parser=Indices.parse, metavar="INT...")
