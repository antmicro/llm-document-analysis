# Copyright (c) 2026 Antmicro <www.antmicro.com>
#
# SPDX-License-Identifier: Apache-2.0


"""
Module containing VectorDB abstract class and its auxiliary dataclasses.
"""


import dataclasses
from abc import ABC, abstractmethod
from typing import Iterable, List, Sequence

from llm_document_analysis.retrieval.vector.types import Vec, VecKind


@dataclasses.dataclass
class Request:
    """
    Search request for VectorDB.
    It expects `limit` closest results to `vec` from vectors called `name`.
    """

    name: str
    vec: Vec
    limit: int


@dataclasses.dataclass
class Entry:
    """
    VectorDB entry.
    Its `uuid` can be used to retrieve `Paragraph` from `Storage`.
    """

    uuid: str


@dataclasses.dataclass
class Result(Entry):
    """
    VectorDB result.
    Additional `score` field expresses database's confidence in the result.
    """

    score: float
    payload: dict[str, list[str]]


@dataclasses.dataclass
class NewEntry(Entry):
    """
    New entry for VectorDB.
    Provided `vecs` are used to position the entry inside the database.
    They must be aligned with `vec_kinds`.
    """

    vecs: Sequence[Vec]


class VectorDB(ABC):
    """
    Abstract class for vector database.
    The database can support multiple vectors for each entry
    (described in `vec_kinds`).
    """

    def __init__(self, vec_kinds: "Sequence[VecKind]") -> None:
        self.vec_kinds = vec_kinds

    @abstractmethod
    def add(self, es: "Sequence[NewEntry]"):
        ...

    @abstractmethod
    def query(self, rs: "Iterable[Request]") -> "dict[str, list[Result]]":
        ...

    @abstractmethod
    def get_points(self, es: Iterable[Entry]) -> List:
        ...
