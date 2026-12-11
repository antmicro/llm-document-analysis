# Copyright (c) 2026 Antmicro <www.antmicro.com>
#
# SPDX-License-Identifier: Apache-2.0


"""
Module containing a LightRAG wrapper.
"""

import json
import os
from itertools import chain
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Optional

from transformers import AutoModel, AutoTokenizer

from llm_document_analysis.config import Config, Configurable
from llm_document_analysis.extract.formats import (
    BBox,
    Document,
    Paragraph,
    SourcedParagraph,
)
from llm_document_analysis.retrieval.filter import filter
from llm_document_analysis.retrieval.rerankers.crossencoder import (
    CrossEncoderReranker,
)
from llm_document_analysis.retrieval.storage.base import DocId, Storage
from llm_document_analysis.utils.lightrag_prompts import (
    context_prompt,
    entity_extraction_examples,
)
from llm_document_analysis.utils.logger import Logger

if TYPE_CHECKING:
    from lightrag.utils import Tokenizer


LLM_MODEL_NAME = None
LLM_BASE_URL = None


def chunk_paragraphs(
    entries: list["Paragraph"],
    tokenizer: "Tokenizer",
    chunk_token_size: int = 1200,
    max_chunk_tokens: int = 5000,
) -> list[dict[str, Any]]:
    """
    Groups source paragraphs into chunks of at most chunk_token_size
    tokens.

    Chunks whose content exceeds max_chunk_tokens are split into pieces
    that fit within the limit, so no chunk is ever re-split downstream.

    Parameters
    ----------
    entries : list[Paragraph]
        Source paragraphs, in document order
    tokenizer : Tokenizer
        Tokenizer used to count tokens
    chunk_token_size : int
        Maximum number of tokens per chunk
    max_chunk_tokens : int
        Hard limit on the number of tokens per chunk

    Returns
    -------
    list[dict[str, Any]]
        Chunks, each with content, tokens, headings, page and bbox
    """
    results: list[dict[str, Any]] = []
    current: list["Paragraph"] = []
    current_tokens = 0

    for entry in entries:
        text = entry.sentences[0] if entry.sentences else ""
        tokens = len(tokenizer.encode(text))
        if current and current_tokens + tokens > chunk_token_size:
            results.extend(
                _split_oversized_chunk(
                    _build_chunk(current, current_tokens),
                    tokenizer,
                    max_chunk_tokens,
                )
            )
            current = []
            current_tokens = 0
        current.append(entry)
        current_tokens += tokens

    if current:
        results.extend(
            _split_oversized_chunk(
                _build_chunk(current, current_tokens),
                tokenizer,
                max_chunk_tokens,
            )
        )

    return results


def _build_chunk(entries: list["Paragraph"], tokens: int) -> dict[str, Any]:
    """
    Builds a chunk record from a list of source paragraphs.

    Parameters
    ----------
    entries : list[Paragraph]
        List of source paragraphs forming the chunk
    tokens : int
        Token count of the chunk

    Returns
    -------
    dict[str, Any]
        Chunk with content, tokens, headings, page and bbox
    """
    first = entries[0]
    content = "\n".join(
        entry.sentences[0] for entry in entries if entry.sentences
    )
    return {
        "content": content,
        "tokens": tokens,
        "headings": list(first.headings),
        "page": first.page,
        "bbox": first.bbox,
    }


def _split_oversized_chunk(
    record: dict[str, Any],
    tokenizer: "Tokenizer",
    max_chunk_tokens: int,
) -> list[dict[str, Any]]:
    """
    Splits a chunk whose content exceeds the hard token limit into
    pieces that fit within it.

    The pieces are substrings of the original content and inherit
    the headings, page and bounding box of the original chunk.

    Parameters
    ----------
    record : dict[str, Any]
        Chunk record to split
    tokenizer : Tokenizer
        Tokenizer used to count and split tokens
    max_chunk_tokens : int
        Hard limit on the number of tokens per piece

    Returns
    -------
    list[dict[str, Any]]
        Chunk records with content within the token limit
    """
    content = record["content"]
    if len(tokenizer.encode(content)) <= max_chunk_tokens:
        return [record]

    special = len(tokenizer.encode(""))
    window = max(1, max_chunk_tokens - special)

    offsets = tokenizer(
        content, add_special_tokens=False, return_offsets_mapping=True
    )["offset_mapping"]
    total = len(offsets)

    pieces = []
    pos = 0
    while pos < total:
        end = min(pos + window, total)
        while end > pos + 1:
            stop = offsets[end][0] if end < total else len(content)
            piece = content[offsets[pos][0] : stop]
            if len(tokenizer.encode(piece)) <= max_chunk_tokens:
                break
            end -= 1
        stop = offsets[end][0] if end < total else len(content)
        piece = content[offsets[pos][0] : stop]
        if piece:
            pieces.append(piece)
        pos = end

    if not pieces:
        return [record]

    return [
        {**record, "content": piece, "tokens": len(tokenizer.encode(piece))}
        for piece in pieces
    ]


async def llm_model_func(
    prompt, system_prompt=None, history_messages=[], **kwargs
) -> str:
    """
    OpenAI API compatible LLM function.
    """
    from lightrag.llm.openai import openai_complete_if_cache

    return await openai_complete_if_cache(
        model=LLM_MODEL_NAME,
        prompt=prompt,
        system_prompt=system_prompt,
        history_messages=history_messages,
        base_url=LLM_BASE_URL,
        api_key="placeholder",
        timeout=600,
        **kwargs,
    )


class LightRAGRetriever(Configurable):
    """
    Wrapper for LightRAG.
    """

    def __init__(
        self,
        llm_model_name: str,
        llm_base_url: str,
        tokenizer: str,
        embedding_model: str,
        embedding_dim: int,
        workspace: Path,
        mode: str,
        entity_types: Optional[str] = None,
        max_parallel_insert: int = 16,
        llm_model_max_async: int = 32,
        embedding_batch_num: int = 64,
        embedding_func_max_async: int = 16,
        llm_timeout: int = 1200,
        llm_max_tokens: int = 9000,
        embedding_provider: str = "local",
        embedding_base_url: Optional[str] = None,
        embedding_model_name: Optional[str] = None,
        config: Optional[Config] = None,
    ):
        """
        Initializes LightRAG parameters.

        Parameters
        ----------
        llm_model_name : str
            Name of the Hugging Face LLM
        llm_base_url : str
            URL to the model running OpenAI API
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
            Available options: local, global, hybrid, mix, naive.
        entity_types : Optional[str]
            Formatted list of entities that can be extracted
            along with their descriptions.
        max_parallel_insert: int
            Maximum number of parallel insert operations
        llm_model_max_async: int
            Maximum number of concurrent LLM calls
        embedding_batch_num: int
            Batch size for embedding computations
        embedding_func_max_async: int
            Maximum number of concurrent embedding function calls
        llm_timeout: int
            Maximum allowed time for LLM generation in seconds
        llm_max_tokens: int
            Maximum number of tokens generated by the LLM
        embedding_provider: str
            Where embeddings are computed: local or openai
        embedding_base_url: Optional[str]
            Base URL of the OpenAI-compatible embeddings endpoint
        embedding_model_name: Optional[str]
            Model name sent to the remote embedding endpoint.
        config : Optional[Config]
            Configuration.
        """
        global LLM_MODEL_NAME
        global LLM_BASE_URL
        LLM_MODEL_NAME = llm_model_name
        LLM_BASE_URL = llm_base_url

        self.tokenizer = AutoTokenizer.from_pretrained(tokenizer)

        self.embedding_provider = (embedding_provider or "local").lower()
        self.embedding_base_url = embedding_base_url
        self.embedding_model_name = embedding_model_name or embedding_model
        self.embedding_dim = embedding_dim
        if self.embedding_provider == "openai":
            self.embedding_model = None
        else:
            self.embedding_model = AutoModel.from_pretrained(embedding_model)
        self.workspace = workspace
        self.mode = mode
        self.entity_types = entity_types

        self.max_parallel_insert = max_parallel_insert
        self.llm_model_max_async = llm_model_max_async
        self.embedding_batch_num = embedding_batch_num
        self.embedding_func_max_async = embedding_func_max_async
        self.llm_timeout = llm_timeout
        self.llm_max_tokens = llm_max_tokens
        self.embedding_max_token_size = 5000

        self.rank = CrossEncoderReranker(**config.get(CrossEncoderReranker))

    async def initialize_rag(self):
        """
        Initializes LightRAG.
        """
        from lightrag import LightRAG
        from lightrag.kg.shared_storage import initialize_pipeline_status
        from lightrag.prompt import PROMPTS
        from lightrag.utils import EmbeddingFunc, setup_logger

        os.environ["LLM_TIMEOUT"] = str(self.llm_timeout)
        os.environ["OPENAI_LLM_MAX_TOKENS"] = str(self.llm_max_tokens)

        setup_logger("lightrag", Logger.get_level_name())
        PROMPTS["entity_extraction_examples"] = entity_extraction_examples

        if self.embedding_provider == "openai":
            from lightrag.llm.openai import openai_embed

            if not self.embedding_base_url:
                raise ValueError(
                    "embedding_base_url must be set when "
                    'embedding_provider = "openai"'
                )

            async def _remote_embed(texts: list[str]):
                return await openai_embed.func(
                    texts,
                    model=self.embedding_model_name,
                    base_url=self.embedding_base_url,
                    api_key="placeholder",
                )

            embedding_func = EmbeddingFunc(
                embedding_dim=self.embedding_dim,
                max_token_size=None,
                func=_remote_embed,
            )
        else:
            from lightrag.llm.hf import hf_embed

            embedding_func = EmbeddingFunc(
                embedding_dim=self.embedding_dim,
                max_token_size=self.embedding_max_token_size,
                func=lambda texts: hf_embed(
                    texts,
                    tokenizer=self.tokenizer,
                    embed_model=self.embedding_model,
                ),
            )

        self.rag = LightRAG(
            working_dir=self.workspace,
            llm_model_func=llm_model_func,
            llm_model_name=LLM_MODEL_NAME,
            embedding_func=embedding_func,
            tokenizer=self.tokenizer,
            addon_params={"entity_types_guidance": self.entity_types}
            if self.entity_types
            else {},
            max_parallel_insert=self.max_parallel_insert,
            llm_model_max_async=self.llm_model_max_async,
            embedding_batch_num=self.embedding_batch_num,
            embedding_func_max_async=self.embedding_func_max_async,
            default_llm_timeout=self.llm_timeout,
        )
        if not os.path.exists(self.workspace):
            os.mkdir(self.workspace)
        await self.rag.initialize_storages()
        await initialize_pipeline_status()

        self.rag.metadata = self.rag.key_string_value_json_storage_cls(
            namespace="metadata",
            workspace="",
            embedding_func=None,
        )
        await self.rag.metadata.initialize()

    @staticmethod
    def _make_chunking_func(
        doc: Document,
        storage: Optional[Storage],
        doc_hash: Optional[str],
        max_chunk_tokens: int = 5000,
    ) -> Callable:
        """
        Creates a per-document chunking function.

        Parameters
        ----------
        doc : Document
            Document being indexed
        storage : Optional[Storage]
            SQL storage to insert the chunks into. If None, the chunks are
            not persisted to the SQL storage.
        doc_hash : Optional[str]
            Document hash used to key the SQL paragraphs
        max_chunk_tokens : int
            Hard limit on the number of tokens per chunk

        Returns
        -------
        Callable
            Chunking function following the legacy LightRAG signature
        """

        def chunking_func(
            tokenizer: "Tokenizer",
            content: str,
            split_by_character: str | None = None,
            split_by_character_only: bool = False,
            chunk_overlap_token_size: int = 100,
            chunk_token_size: int = 1200,
        ) -> list[dict[str, Any]]:
            records = chunk_paragraphs(
                doc.entries,
                tokenizer,
                chunk_token_size,
                max_chunk_tokens,
            )

            if storage is not None and doc_hash is not None:
                storage.add_document_paragraphs(
                    hash=doc_hash,
                    paragraphs=[
                        Paragraph(
                            headings=record["headings"],
                            sentences=[record["content"]],
                            page=record["page"],
                            bbox=record["bbox"],
                        )
                        for record in records
                    ],
                )

            return [
                {
                    "tokens": record["tokens"],
                    "content": record["content"],
                    "chunk_order_index": index,
                }
                for index, record in enumerate(records)
            ]

        return chunking_func

    async def insert_file(
        self,
        doc: Document,
        doc_id: DocId,
        storage: Optional[Storage] = None,
        doc_hash: Optional[str] = None,
    ):
        """
        Indexes file and adds to graph storage.

        When storage and doc_hash are provided, the LightRAG chunks
        are inserted into the SQL paragraphs table.

        Parameters
        ----------
        doc : Document
            Document to add
        doc_id: DocId
            ID of the document
        storage : Optional[Storage]
            SQL storage to insert the LightRAG chunks into
        doc_hash : Optional[str]
            Document hash used to key the SQL paragraphs
        """
        formatted = "\n".join(
            list(chain(*[[s for s in par.sentences] for par in doc.entries]))
        )
        self.rag.chunking_func = self._make_chunking_func(
            doc, storage, doc_hash, self.embedding_max_token_size
        )
        await self.rag.ainsert(formatted, file_paths=doc.path, ids=str(doc_id))

    async def remove_file(self, doc_id: DocId):
        """
        Removes document entries from graph storage.

        Parameters
        ----------
        doc_id: DocId
            ID of the document
        """
        await self.rag.adelete_by_doc_id(doc_id)

    async def list_files(self) -> dict[str, Any]:
        """
        Lists documents in the LightRAG knowledge base.

        Returns
        -------
        dict[str, Any]
            Document IDs and additional information
        """
        from lightrag.base import DocStatus

        return await self.rag.get_docs_by_status(DocStatus.PROCESSED)

    async def add_metadata(self, doc_name: str, payload: dict[str, list[str]]):
        """
        Adds document metadata.

        Parameters
        ----------
        doc_name : str
            Name of the document file.
        payload : dict[str, list[str]]
            Additional information about document
        """
        await self.rag.metadata.upsert({doc_name: payload})

    async def get_metadata(self, results: list[Any]):
        for entry in results:
            filename = entry["file_path"].split("/")[-1]
            metadata = await self.rag.metadata.get_by_id(filename)
            entry["payload"] = metadata
            if metadata:
                entry["device"] = metadata["device_name"]
        return results

    def format_context(self, entities, relationships, chunks, references):
        from lightrag.prompt import PROMPTS

        entities = [
            {
                key: entry.get(key, "")
                for key in [
                    "device",
                    "entity_name",
                    "entity_type",
                    "description",
                ]
            }
            for entry in entities
        ]
        relationships = [
            {
                key: entry.get(key, "")
                for key in ["device", "src_id", "tgt_id", "description"]
            }
            for entry in relationships
        ]

        entities_str = "\n".join(
            json.dumps(entity, ensure_ascii=False) for entity in entities
        )
        relationships_str = "\n".join(
            json.dumps(relation, ensure_ascii=False)
            for relation in relationships
        )

        prepared_chunks = [
            f"{chunk.get('device', [])} "
            f"reference_id: {chunk['reference_id']}\n"
            f"{chunk['content']}"
            for chunk in chunks
        ]
        text_units_str = "\n\n".join(prepared_chunks)
        reference_list_str = "\n".join(
            f"[{ref['reference_id']}] {ref['file_path']}"
            for ref in references
            if ref["reference_id"]
        )

        context = PROMPTS["kg_query_context"].format(
            entities_str=entities_str,
            relations_str=relationships_str,
            text_chunks_str=text_units_str,
            reference_list_str=reference_list_str,
        )
        return context_prompt.format(
            response_type="Multiple Paragraphs",
            user_prompt="n/a",
            context_data=context,
        )

    def _chunk_locations(
        self,
        doc_id: int,
        storage: Storage,
    ) -> list[tuple[Optional[int], Optional[BBox], Optional[int]]]:
        """
        Resolves the page and bounding box of every LightRAG chunk of a
        document.

        The chunking function guarantees that no chunk exceeds the
        embedding token limit, so LightRAG stores chunks without
        splitting or renumbering them. The paragraphs it wrote to the
        SQL storage are therefore one per chunk, in chunk order, and
        line up directly with the chunk order indexes.

        Parameters
        ----------
        doc_id : int
            Document ID
        storage : Storage
            SQL storage holding the document paragraphs

        Returns
        -------
        list[tuple[Optional[int], Optional[BBox], Optional[int]]]
            Page number and bounding box of each chunk, in chunk order
        """
        try:
            entry = storage.get_document_entry(doc_id)
        except Exception:
            Logger.warning(
                f"Could not resolve document {doc_id} for chunk locations"
            )
            return []

        return [
            (p.page, p.bbox, p.par_id)
            for p in storage.get_document_paragraphs_by_hash(entry.hash)
        ]

    async def query(
        self,
        question: str,
        documents: list[str] = [],
        keywords: dict[str, list[str]] = {},
        storage: Optional[Storage] = None,
    ) -> tuple[str, list[SourcedParagraph]]:
        """
        Performs a query.

        Parameters
        ----------
        question : str
            Query text
        documents : list[str]
            IDs of documents in chat context
        keywords : dict[str, list[str]]
            Keywords to use for filtering
        storage : Optional[Storage]
            SQL storage used to resolve the page and bounding box
            of the returned paragraphs

        Returns
        -------
        tuple[str, list[SourcedParagraph]]
            Prompt to pass to the model and a list of paragraphs
        """
        from lightrag import QueryParam

        if not documents:
            return question, []

        param = QueryParam(
            mode=self.mode,
            only_need_context=True,
            only_need_prompt=False,
            source_documents=documents,
        )
        try:
            result = await self.rag.aquery_data(question, param=param)
        except Exception as e:
            Logger.error("LightRAG exception:", e)
            result = {}
            result["data"] = {}

        entities = filter(
            await self.get_metadata(result["data"].get("entities", [])),
            keywords,
        )
        relationships = filter(
            await self.get_metadata(result["data"].get("relationships", [])),
            keywords,
        )
        chunks = filter(
            await self.get_metadata(result["data"].get("chunks", [])), keywords
        )

        references = result["data"].get("references", [])
        files = set(
            [entry["file_path"] for entry in entities + relationships + chunks]
        )
        references = [ref for ref in references if ref["file_path"] in files]

        locations_by_doc = {}

        def document_locations(
            doc_id: int, store: Storage
        ) -> list[tuple[Optional[int], Optional[BBox], Optional[int]]]:
            if doc_id not in locations_by_doc:
                locations_by_doc[doc_id] = self._chunk_locations(doc_id, store)
            return locations_by_doc[doc_id]

        paragraphs = []
        for chunk in chunks:
            path = ""
            for ref in references:
                if ref["reference_id"] == chunk["reference_id"]:
                    path = ref["file_path"]

            parts = chunk["chunk_id"].split("-chunk-")
            if not (len(parts) == 2 and parts[0].isdigit()):
                Logger.warning(
                    f"Skipping chunk with malformed ID: {chunk['chunk_id']}"
                )
                continue
            doc_id = int(parts[0])
            if documents and str(doc_id) not in documents:
                continue
            page, bbox, par_id = None, None, None
            if storage is not None:
                index = None
                if parts[1].isdigit():
                    index = int(parts[1])
                elif isinstance(chunk.get("chunk_order_index"), int):
                    index = chunk["chunk_order_index"]
                if index is not None:
                    locations = document_locations(doc_id, storage)
                    if index < len(locations):
                        page, bbox, par_id = locations[index]

            paragraphs.append(
                SourcedParagraph(
                    headings=[chunk["content"].split("\n")[0]],
                    sentences=[chunk["content"]],
                    source=path,
                    filename=Path(path).name,
                    doc_id=doc_id,
                    par_id=par_id,
                    page=page,
                    bbox=bbox,
                )
            )

        sys_prompt = self.format_context(
            entities, relationships, chunks, references
        )
        prompt = "\n\n".join([sys_prompt, "---User Query---", question])

        return prompt, paragraphs
