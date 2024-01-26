# Copyright (c) 2026 Antmicro <www.antmicro.com>
#
# SPDX-License-Identifier: Apache-2.0


"""
Module containing BGE-M3 encoder.
"""

import gc
from typing import Iterable

from llm_document_analysis.retrieval.encoders.base import Encoder
from llm_document_analysis.retrieval.vector.types import DenseVec, SparseVec
from llm_document_analysis.utils.logger import disable_tqdm


class BGEM3Encoder(Encoder):
    """
    BGE-M3 based encoder model capable of dense and sparse encodings.
    """

    def __init__(
        self, name_or_path: str = "BAAI/bge-m3", disable_logging: bool = True
    ) -> None:
        self.disable_logging = disable_logging
        self.name_or_path = name_or_path
        self.model = None
        self.load()

    def load(self):
        if self.disable_logging:
            with disable_tqdm():
                import FlagEmbedding
        else:
            import FlagEmbedding

        self.model = FlagEmbedding.BGEM3FlagModel(
            self.name_or_path, use_fp16=True
        )

    def unload(self):
        if not self.model:
            raise RuntimeError("Couldn't unload the uninitialized model")

        del self.model
        gc.collect()
        self.model = None

        import torch

        torch.cuda.empty_cache()

    def encode(self, content: "Iterable[str] | str"):
        import torch

        if isinstance(content, str):
            content = [content]

        with torch.no_grad():
            enc = self.model.encode(
                content,
                batch_size=96,
                return_dense=True,
                return_sparse=True,
                max_length=1024,
            )

        dense = [DenseVec.from_vec(x) for x in enc["dense_vecs"]]
        sparse = [SparseVec.from_mapping(x) for x in enc["lexical_weights"]]
        return dense, sparse

    @classmethod
    def config_name(cls) -> str:
        return "bge_m3"
