# Copyright (c) 2026 Antmicro <www.antmicro.com>
#
# SPDX-License-Identifier: Apache-2.0


"""
Module loading the dataset and preparing the database for evaluation.
"""

from pathlib import Path

import yaml

from llm_document_analysis.cli import LOCAL_ID
from llm_document_analysis.db import Database
from llm_document_analysis.extract.formats import Document
from llm_document_analysis.retrieval.storage.entry import DocId

DATASET_DIR = Path("dataset")


def list_datasets() -> list[str]:
    """
    Lists names of the available datasets.

    Returns
    -------
    list[str]
        Sorted names of the dataset directories
    """
    return sorted(d.name for d in DATASET_DIR.iterdir() if d.is_dir())


def load_dataset(dataset: str) -> list[dict]:
    """
    Loads the dataset from YAML file.

    Parameters
    ----------
    dataset : str
        Name of the dataset

    Returns
    -------
    list[dict]
        Dataset entries
    """
    path = DATASET_DIR / dataset / "prompts.yml"
    with open(path, "rt", encoding="utf-8") as f:
        return yaml.safe_load(f)["prompts"]


def get_source_paths(entry: dict) -> list[str]:
    """
    Lists paths of the documents the dataset entry is based on.

    Parameters
    ----------
    entry : dict
        Dataset entry

    Returns
    -------
    list[str]
        Paths of the source documents relative to the dataset directory
    """
    return [s["document"]["path"] for s in entry["sources"]]


def get_source_names(entry: dict) -> list[str]:
    """
    Lists names of the documents the dataset entry is based on.

    Parameters
    ----------
    entry : dict
        Dataset entry

    Returns
    -------
    list[str]
        File names of the source documents
    """
    return [Path(path).name for path in get_source_paths(entry)]


def set_context(db: Database, entries: list[dict]):
    """
    Prepares database for LLM inference.
    Removes all documents from context and adds only allowed documents.

    Parameters
    ----------
    db : Database
        Database with dataset documents
    entries : list[dict]
        Dataset entries whose source documents are included in the context
    """
    all_ids = list(db.storage.get_chat_context_document_ids(LOCAL_ID))
    for doc_id in all_ids:
        db.remove_chat_context_document(LOCAL_ID, doc_id)
    names = set()
    for entry in entries:
        names.update(get_source_names(entry))
    for name in names:
        db.add_chat_context_document(LOCAL_ID, get_document_id(db, name))


def get_document_id(db: Database, name: str) -> DocId:
    """
    Finds the ID of the document.

    Parameters
    ----------
    db : Database
        Database with dataset documents
    name : str
        Name of the document

    Returns
    -------
    DocId
        ID of the document

    Raises
    ------
    ValueError
        Raised when the document is not in the database
    """
    doc_id = db.storage.get_document_id_by_name(name)
    if doc_id is None:
        raise ValueError(f"Document '{name}' is not in the database")
    return doc_id


def get_document(db: Database, name: str) -> Document:
    """
    Loads the stored content of the document.

    Parameters
    ----------
    db : Database
        Database with dataset documents
    name : str
        Name of the document

    Returns
    -------
    Document
        Paragraphs the document was parsed into
    """
    return db.get_chat_document(LOCAL_ID, get_document_id(db, name))
