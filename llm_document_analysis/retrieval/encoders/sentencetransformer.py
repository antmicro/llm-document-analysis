# Copyright (c) 2026 Antmicro <www.antmicro.com>
#
# SPDX-License-Identifier: Apache-2.0


"""
Module containing encoder model using sentence_transformers.
"""

from typing import Iterable

from llm_document_analysis.retrieval.encoders.base import Encoder
from llm_document_analysis.retrieval.vector.types import DenseVec


class SentenceTransformerEncoder(Encoder):
    """
    SentenceTransformer based encoder model capable of only dense embeddings.
    """

    def __init__(self, name_or_path: str) -> None:
        import sentence_transformers

        self.model = sentence_transformers.SentenceTransformer(
            model_name_or_path=name_or_path
        )

    def encode(self, content: Iterable[str] | str):
        if isinstance(content, str):
            content = [content]

        return [DenseVec.from_vec(x) for x in self.model.encode(content)]

    @classmethod
    def config_name(cls) -> str:
        return "sentence_transformer"
