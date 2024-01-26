# Copyright (c) 2026 Antmicro <www.antmicro.com>
#
# SPDX-License-Identifier: Apache-2.0


"""
Module containing multiple vector classes.
"""

from abc import ABC, abstractmethod
from enum import Enum
from typing import Sequence


class VecKind(ABC):
    """
    Abstract class for vector kind.
    It contains the name and allows for defining a schema in VectorDB.
    """

    def __init__(self, name: str) -> None:
        self.name = name

    @abstractmethod
    def matches(self, vec: "Vec") -> bool:
        ...


class DenseVecKind(VecKind):
    """
    Kind for dense vectors.
    It defines size of the vector and distance metric.
    """

    class Distance(Enum):
        """Distance metric enumerator."""

        COSINE = 1
        DOT = 2

    def __init__(self, name: str, size: int, distance) -> None:
        super().__init__(name)
        self.size = size
        self.distance = distance

    def matches(self, vec: "Vec") -> bool:
        if isinstance(vec, DenseVec):
            return True

        return False


class SparseVecKind(VecKind):
    """
    Kind for sparse vectors.
    """

    def __init__(self, name: str) -> None:
        super().__init__(name)

    def matches(self, vec: "Vec") -> bool:
        if isinstance(vec, SparseVec):
            return True

        return False


class Vec(ABC):
    """
    Abstract class for vectors.
    """

    def __init__(self) -> None:
        self.data = None


class DenseVec(Vec):
    """
    Dense vector. It matches `DenseVecKind`.
    """

    @classmethod
    def from_vec(cls, vec: Sequence):
        o = cls()
        o.data = vec
        return o

    @property
    def size(self):
        return len(self.data)


class SparseVec(Vec):
    """
    Sparse vector. It matches `SparseVecKind`.
    """

    @classmethod
    def from_mapping(cls, mapping: dict):
        o = cls()
        o.data = mapping
        return o

    @classmethod
    def from_idx_and_val(cls, indices: Sequence, values: Sequence):
        o = cls()
        o.data = {k: v for k, v in zip(indices, values)}
        return o

    @property
    def indices(self) -> Sequence:
        return self.data.keys()

    @property
    def values(self) -> Sequence:
        return self.data.values()
