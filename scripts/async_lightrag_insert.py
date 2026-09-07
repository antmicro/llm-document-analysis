# Copyright (c) 2026 Antmicro <www.antmicro.com>
#
# SPDX-License-Identifier: Apache-2.0


"""
Module for parsing datasheets with LightRAG.
"""

import asyncio
import json
import sys
import traceback
from itertools import chain

from llm_document_analysis.cli import LOCAL_ID
from llm_document_analysis.config import Config
from llm_document_analysis.db import Database, DocumentInsertQueryDB
from llm_document_analysis.extract.scraping import (
    expand_patterns,
)
from llm_document_analysis.utils.global_types import (
    SourceTypes,
)

SOURCE = sys.argv[1]
CONFIG = sys.argv[2]


async def async_lightrag_insert(
    source: str,
    n_parallel_docs: int = 4,
    config_path: str = "scripts/configs/lightrag.toml",
):
    """
    Inserts documents.

    Parameters
    ----------
    source : str
        Glob pattern to find matching files
    n_parallel_docs: int
        Number of documents passed to LightRAG at once
    config_path : str
        Path to file with TOML configuration
    """
    config = Config.from_toml(config_path, skip_non_existing=True)
    db = Database(**config.get(Database), config=config)
    await db.initialize_lightrag()

    documents = expand_patterns([source])
    batched_documents = [
        documents[x : x + n_parallel_docs]
        for x in range(0, len(documents), n_parallel_docs)
    ]

    count = 0
    failed = []
    traces = ""

    for batch in batched_documents:
        formatted = []
        paths = []
        ids = []
        for document in batch:
            content = document.read_bytes()
            hash = db._hash_document(content)
            exists_hash = db.storage.contains_document_hash(hash)

            if not exists_hash:
                try:
                    doc = db._parse(document, SourceTypes.PDF)
                    doc_id = db.storage.add_document(
                        query=DocumentInsertQueryDB(
                            path=str(document),
                            name=document.name,
                            source_type=SourceTypes.PDF,
                            tag="",
                            owner_id=LOCAL_ID,
                        ).to_storage_query(hash)
                    )
                    db.storage.add_document_paragraphs(
                        hash=hash,
                        paragraphs=doc.entries,
                    )
                    formatted.append(
                        "\n".join(
                            list(
                                chain(
                                    *[
                                        [s for s in par.sentences]
                                        for par in doc.entries
                                    ]
                                )
                            )
                        )
                    )
                    paths.append(doc.path)
                    ids.append(doc_id)
                    count += 1
                except Exception:
                    print(f"FAILED TO PROCESS {str(document)}")
                    failed += str(document)
                    trace = traceback.format_exc()
                    print(trace)
                    traces += trace
            else:
                doc_id = db.storage.get_document_id(
                    query=DocumentInsertQueryDB(
                        path=str(document),
                        name=document.name,
                        source_type=SourceTypes.PDF,
                        tag="",
                        owner_id=LOCAL_ID,
                    ).to_storage_query(hash)
                )
                content = list(db.storage.get_document_content(hash=hash))
                formatted.append("\n".join(content))
                paths.append(str(document))
                ids.append(doc_id)
                count += 1

        await db.rag.rag.ainsert(formatted, file_paths=paths, ids=ids)
        print(f"PROCESSED {count} DOCUMENTS")

    with open("failed.txt", "w") as f:
        json.dump(failed, f)

    with open("errors.txt", "w") as f:
        f.write(traces)


asyncio.run(async_lightrag_insert(SOURCE, config_path=CONFIG))
