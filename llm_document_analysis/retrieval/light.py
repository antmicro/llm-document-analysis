# Copyright (c) 2026 Antmicro <www.antmicro.com>
#
# SPDX-License-Identifier: Apache-2.0


"""
Module containing a LightRAG wrapper.
"""

import os
from itertools import chain
from pathlib import Path

from lightrag import LightRAG, QueryParam
from lightrag.kg.shared_storage import initialize_pipeline_status
from lightrag.llm.hf import hf_embed
from lightrag.prompt import PROMPTS
from lightrag.utils import EmbeddingFunc
from transformers import AutoModel, AutoTokenizer

from llm_document_analysis.config import Configurable
from llm_document_analysis.extract.formats import Document
from llm_document_analysis.utils.lightrag_hf import hf_model_complete


class LightRAGRetriever(Configurable):
    """
    Wrapper for LightRAG.
    """

    def __init__(
        self,
        llm_model_name: str,
        tokenizer: str,
        embedding_model: str,
        embedding_dim: int,
        workspace: Path,
        mode: str,
    ):
        """
        Initializes LightRAG parameters.

        Parameters
        ----------
        llm_model_name : str
            Name of the Hugging Face LLM
        tokenizer : str
            Name of the Hugging Face tokenizer model
        embedding_model : str
            Name of the Hugging Face embedding model
        embedding_dim : int
            Dimension of the embeddings
            Must match embedding_model
        workspace : Path
            Path to the LightRAG workspace
        mode : str
            LightRAG mode to use when generating an answer.
            Available options: local, global, hybrid. mix. naive.
        """
        self.llm_model_name = llm_model_name
        self.tokenizer = tokenizer
        self.embedding_model = embedding_model
        self.embedding_dim = embedding_dim
        self.workspace = workspace
        self.mode = mode

    async def initialize_rag(self):
        """
        Initializes LightRAG.
        """
        self.rag = LightRAG(
            working_dir=self.workspace,
            llm_model_func=hf_model_complete,
            llm_model_name=self.llm_model_name,
            embedding_func=EmbeddingFunc(
                embedding_dim=self.embedding_dim,
                max_token_size=5000,
                func=lambda texts: hf_embed(
                    texts,
                    tokenizer=AutoTokenizer.from_pretrained(self.tokenizer),
                    embed_model=AutoModel.from_pretrained(
                        self.embedding_model
                    ),
                ),
            ),
        )
        if not os.path.exists(self.workspace):
            os.mkdir(self.workspace)
        await self.rag.initialize_storages()
        await initialize_pipeline_status()

    def insert_file(self, doc: Document):
        """
        Indexes file and adds to graph storage.

        Parameters
        ----------
        doc : Document
            Document to add
        """
        formatted = "\n".join(
            list(chain(*[[s for s in par.sentences] for par in doc.entries]))
        )
        self.rag.insert(formatted, file_paths=doc.path)

    def query(self, question: str) -> str:
        """
        Performs a query.

        Parameters
        ----------
        question : str
            Query text

        Returns
        -------
        str
            Prompt to pass to the model
        """
        param = QueryParam(
            mode=self.mode,
            only_need_context=False,
            only_need_prompt=True,
        )
        result = self.rag.query(question, param=param)
        if result == PROMPTS["fail_response"]:
            return question
        else:
            return result
