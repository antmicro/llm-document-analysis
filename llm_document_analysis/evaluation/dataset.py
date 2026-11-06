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


def load_dataset(dataset: str) -> list[dict[str, str]]:
    """
    Loads the dataset from YAML file.

    Parameters
    ----------
    dataset : str
        Name of the dataset

    Returns
    -------
    list[dict[str, str]]
        Dataset entries
    """
    with open(f"dataset/{dataset}/prompts.yml", "rt", encoding="utf-8") as f:
        dataset = yaml.safe_load(f)
    return dataset["prompts"]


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
    return [Path(s["document"]["path"]).name for s in entry["sources"]]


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
    for id in all_ids:
        db.remove_chat_context_document(LOCAL_ID, id)
    names = set()
    for entry in entries:
        names.update(get_source_names(entry))
    for name in names:
        id = db.storage.get_document_id_by_name(name)
        db.add_chat_context_document(LOCAL_ID, id)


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

    Raises
    ------
    ValueError
        Raised when the document is not in the database
    """
    doc_id = db.storage.get_document_id_by_name(name)
    if doc_id is None:
        raise ValueError(f"Document '{name}' is not in the database")
    return db.get_chat_document(LOCAL_ID, doc_id)
