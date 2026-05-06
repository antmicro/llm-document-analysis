# Copyright (c) 2026 Antmicro <www.antmicro.com>
#
# SPDX-License-Identifier: Apache-2.0


"""
Module containing vector database based on Qdrant.
"""

import typing
from itertools import chain
from typing import Iterable, List, Optional, Sequence

from llm_document_analysis.retrieval.vector.base import (
    Entry,
    NewEntry,
    Request,
    Result,
    VectorDB,
)
from llm_document_analysis.retrieval.vector.types import (
    DenseVec,
    DenseVecKind,
    SparseVec,
    SparseVecKind,
    VecKind,
)

if typing.TYPE_CHECKING:
    from qdrant_client.conversions import common_types as types


class QdrantVectorDB(VectorDB):
    """
    Qdrant based vector database.
    Multiple vectors (sparse and dense) are supported for each entry.
    """

    def __init__(
        self,
        vec_kinds: Iterable[VecKind],
        name: str,
        location: str,
    ) -> None:
        super().__init__(vec_kinds)
        from qdrant_client import QdrantClient

        self.client = QdrantClient(path=location)
        self.collection = name

        try:
            self._create_collection()
        except ValueError:
            pass

    def _convert_dense_distance(self, dst):
        from qdrant_client import models

        if dst == DenseVecKind.Distance.COSINE:
            return models.Distance.COSINE
        elif dst == DenseVecKind.Distance.DOT:
            return models.Distance.DOT

    def _create_collection(self):
        from qdrant_client import models

        vectors_config = {}
        sparse_vectors_config = {}

        for kind in self.vec_kinds:
            if kind.name in chain(vectors_config, sparse_vectors_config):
                msg = f"Vector '{kind.name}' already exists"
                raise ValueError(msg)

            if isinstance(kind, DenseVecKind):
                vectors_config[kind.name] = models.VectorParams(
                    size=kind.size,
                    distance=self._convert_dense_distance(kind.distance),
                )

            elif isinstance(kind, SparseVecKind):
                sparse_vectors_config[kind.name] = models.SparseVectorParams(
                    index=models.SparseIndexParams(on_disk=False)
                )

            else:
                msg = f"Unsupported kind: {kind.__class__.__name__}"
                raise ValueError(msg)

        self.client.create_collection(
            self.collection,
            vectors_config=vectors_config,
            sparse_vectors_config=sparse_vectors_config,
        )

    def add(self, es: Iterable[NewEntry]):
        from qdrant_client import models

        points = []
        for e in es:
            vector = {}
            for vk, v in zip(self.vec_kinds, e.vecs):
                if not vk.matches(v):
                    msg = (
                        f"Vector '{v.__class__.__name__}' "
                        f"doesn't match '{vk.__class__.__name__}'"
                    )

                    raise ValueError(msg)

                if isinstance(vk, DenseVecKind):
                    vector[vk.name] = v.data

                elif isinstance(vk, SparseVecKind):
                    vector[vk.name] = models.SparseVector(
                        indices=v.indices,
                        values=v.values,
                    )

                else:
                    msg = f"Unsupported kind: {vk.__class__.__name__}"
                    raise ValueError(msg)

            points.append(
                models.PointStruct(
                    id=e.uuid,
                    vector=vector,
                )
            )

        self.client.upsert(
            collection_name=self.collection, wait=True, points=points
        )

    def remove(self, es: Iterable[Entry]):
        from qdrant_client import models

        ids = [e.uuid for e in es]
        self.client.delete(
            collection_name=self.collection,
            wait=True,
            points_selector=models.PointIdsList(points=ids),
        )

    def add_payload(self, uuids: Iterable[str], payload: dict[str, list[str]]):
        self.client.overwrite_payload(
            collection_name=self.collection,
            payload=payload,
            points=uuids,
        )

    def query(
        self,
        rs: Sequence[Request],
        allowed: Optional[Sequence[str]],
    ) -> dict[str, list[Result]]:
        from qdrant_client import models
        from qdrant_client.models import Filter, HasIdCondition

        vecs = {v.name: v for v in self.vec_kinds}
        used_vec_names = set()
        requests = []
        for r in rs:
            if r.name not in vecs:
                msg = f"Vector '{r.name}' doesn't exist"
                raise ValueError(msg)

            if r.name in used_vec_names:
                msg = f"Vector '{r.name}' was already used"
                raise ValueError(msg)

            if not vecs[r.name].matches(r.vec):
                msg = (
                    f"Vector '{r.name}' of '{r.vec.__class__.__name__}' "
                    f"doesn't match '{vecs[r.name].__class__.__name__}'"
                )
                raise ValueError(msg)

            used_vec_names.add(r.name)

            query_vector = None

            if isinstance(r.vec, DenseVec):
                query_vector = models.NamedVector(
                    name=r.name, vector=r.vec.data
                )

            elif isinstance(r.vec, SparseVec):
                query_vector = models.NamedSparseVector(
                    name=r.name,
                    vector=models.SparseVector(
                        indices=r.vec.indices, values=r.vec.values
                    ),
                )

            requests.append(
                models.SearchRequest(
                    vector=query_vector,
                    limit=r.limit,
                    filter=Filter(must=[HasIdCondition(has_id=allowed)]),
                    with_payload=True,
                )
            )

        responses = self.client.search_batch(
            collection_name=self.collection,
            requests=requests,
        )

        out = {}

        for request, response in zip(rs, responses):
            out[request.name] = [
                Result(uuid=r.id, score=r.score, payload=r.payload)
                for r in response
            ]

        return out

    def get_points(self, es: Iterable[Entry]) -> "List[types.Record]":
        ids = [e.uuid for e in es]
        return self.client.retrieve(collection_name=self.collection, ids=ids)
