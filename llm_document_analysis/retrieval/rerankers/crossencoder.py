# Copyright (c) 2026 Antmicro <www.antmicro.com>
#
# SPDX-License-Identifier: Apache-2.0


"""
Module containing CrossEncoder based reranker.
"""

import gc
from typing import Iterable, Sequence

from llm_document_analysis.extract.formats import SourcedParagraph
from llm_document_analysis.retrieval.rerankers.base import Reranker


class CrossEncoderReranker(Reranker):
    """
    CrossEncoder based reranker.
    """

    def __init__(
        self, name_or_path: str = "cross-encoder/ms-marco-MiniLM-L-12-v2"
    ) -> None:
        self.name_or_path = name_or_path
        self.model = None
        self.load()

    def load(self):
        import sentence_transformers

        self.model = sentence_transformers.CrossEncoder(
            model_name=self.name_or_path
        )

    def unload(self):
        if not self.model:
            raise RuntimeError("Couldn't unload the uninitialized model")

        del self.model
        gc.collect()
        self.model = None

        import torch

        torch.cuda.empty_cache()

    def score(self, pairs: Sequence[tuple[str, str]]) -> Sequence[float]:
        import numpy as np

        if pairs:
            return self.model.predict(pairs)
        else:
            return np.array([])

    def rank_paragraphs(
        self, paragraphs: Iterable[SourcedParagraph], text: str
    ) -> Sequence[float]:
        import numpy as np

        scores = self.score([(text, p.format()) for p in paragraphs])
        if scores.tolist():
            # Calculate softmax
            scores = np.exp(scores) / np.sum(np.exp(scores))
        return [float(score) for score in scores]

    @classmethod
    def config_name(cls) -> str:
        return "cross_encoder"
