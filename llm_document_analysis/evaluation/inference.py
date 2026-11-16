# Copyright (c) 2026 Antmicro <www.antmicro.com>
#
# SPDX-License-Identifier: Apache-2.0


"""
Module collecting model responses to the dataset questions.
"""

import asyncio
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from enum import Enum
from functools import partial
from pathlib import Path
from typing import Annotated

import tqdm
import typer

from llm_document_analysis.chat.llms.base import ChatModel
from llm_document_analysis.chat.llms.model_registry import (
    init_model_from_config,
)
from llm_document_analysis.cli import (
    LOCAL_ID,
    CLICommand,
    config_option_skip_non_existing,
)
from llm_document_analysis.config import Config, Recommended
from llm_document_analysis.db import Database
from llm_document_analysis.evaluation.dataset import (
    get_document,
    get_source_names,
    get_source_paths,
    list_datasets,
    load_dataset,
    set_context,
)
from llm_document_analysis.extract.formats import SourcedParagraph
from llm_document_analysis.extract.images import ImageInput, PromptExtractor
from llm_document_analysis.utils.global_types import ModelNames


class ContextSource(str, Enum):
    """
    Sources of the context given to the model answering the question.
    """

    retrieval = "retrieval"
    extraction = "extraction"
    none = "none"
    image = "image"


def get_context(
    db: Database,
    model: ChatModel,
    entry: dict,
    context_source: ContextSource,
) -> tuple[str, list[SourcedParagraph], bool]:
    """
    Prepares the prompt and the context for answering the question.

    Parameters
    ----------
    db : Database
        Database with dataset documents
    model : ChatModel
        Model answering the question
    entry : dict
        Dataset entry
    context_source : ContextSource
        Context given to the model

    Returns
    -------
    tuple[str, list[SourcedParagraph], bool]
        Prompt, paragraphs used as the context and whether the prompt
        is complete
    """
    question = entry["question"]
    if context_source == ContextSource.none:
        return question, [], True
    if context_source == ContextSource.extraction:
        paragraphs: list[SourcedParagraph] = []
        for name in get_source_names(entry):
            document = get_document(db, name)
            paragraphs.extend(
                p.add_source(document.path, name) for p in document.entries
            )
        return question, paragraphs, False

    keywords = model.extract_keywords(question) if db.filtering else {}
    if db.lightrag:
        prompt, paragraphs = asyncio.run(
            db.graph_query(question, LOCAL_ID, keywords)
        )
        return prompt, paragraphs, True
    retrieved, _, _ = db.query(question, 5, LOCAL_ID, keywords=keywords)
    return question, list(retrieved), False


def make_test_case(
    entry: dict,
    response: str,
    paragraphs: list[SourcedParagraph],
    retrieval_time: float,
    llm_time: float,
) -> dict:
    """
    Creates the test case from the answer to the dataset entry.

    Parameters
    ----------
    entry : dict
        Dataset entry
    response : str
        Answer of the model
    paragraphs : list[SourcedParagraph]
        Paragraphs used as the context
    retrieval_time : float
        Time of preparing the context
    llm_time : float
        Time of generating the answer

    Returns
    -------
    dict
        Test case with the answer, the context and the timings
    """
    return {
        "input": entry["question"],
        "actual_output": response,
        "expected_output": entry["answer"],
        "retrieval_context": [p.model_dump(mode="json") for p in paragraphs],
        "expected_sources": get_source_paths(entry),
        "retrieval_time": retrieval_time,
        "llm_time": llm_time,
        "total_time": retrieval_time + llm_time,
    }


def answer_question(
    db: Database,
    model: ChatModel,
    context_source: ContextSource,
    entry: dict,
) -> dict:
    """
    Answers the question from the dataset entry.

    Parameters
    ----------
    db : Database
        Database with dataset documents
    model : ChatModel
        Model answering the question
    context_source : ContextSource
        Context given to the model
    entry : dict
        Dataset entry

    Returns
    -------
    dict
        Test case with the answer, the context and the timings
    """
    start_time = time.time()
    prompt, paragraphs, raw = get_context(db, model, entry, context_source)
    retrieval_time = time.time() - start_time

    llm_start_time = time.time()
    response, _, _ = asyncio.run(
        model.generate(
            prompt,
            context=[] if raw else [p.format() for p in paragraphs],
            history=None,
            raw=raw,
        )
    )
    llm_time = time.time() - llm_start_time

    return make_test_case(
        entry, response, paragraphs, retrieval_time, llm_time
    )


def answer_from_image(db: Database, config: Config, entry: dict) -> dict:
    """
    Answers the question by sending its source image to the VLM.

    Parameters
    ----------
    db : Database
        Database with dataset documents
    config : Config
        Configuration
    entry : dict
        Dataset entry

    Returns
    -------
    dict
        Test case with the answer and the timings

    Raises
    ------
    ValueError
        Raised when the question has other than one source image
    """
    sources = get_source_names(entry)
    if len(sources) != 1:
        raise ValueError(
            f"'{entry['question']}' needs exactly one source image"
        )
    path = Path(get_document(db, sources[0]).path)
    extractor = PromptExtractor(
        **config.get(PromptExtractor) | {"prompt": entry["question"]}
    )
    image = ImageInput(
        data=path.read_bytes(),
        format=path.suffix.removeprefix(".").lower(),
    )

    start_time = time.time()
    response = extractor.extract(image, label="").text
    llm_time = time.time() - start_time

    return make_test_case(entry, response, [], 0, llm_time)


@CLICommand([Database])
def run_inference(
    llm_model_name: Annotated[
        ModelNames, Recommended(ModelNames.MISTRAL)
    ] = None,
    dataset: str = "all",
    test_file: Path = Path("test.json"),
    only_context: bool = False,
    context_source: ContextSource = ContextSource.retrieval,
    config: Annotated[
        Config, config_option_skip_non_existing
    ] = "llm-analysis.toml",
):
    """
    Collects LLM responses to prompts from the dataset.
    Saves prepared test cases in JSON format.

    Parameters
    ----------
    llm_model_name : Annotated[ModelNames, Recommended(ModelNames.MISTRAL)]
        Name of the model used for generation
    dataset : str
        Name of the dataset
    test_file : Path
        Path to the file with test cases
    only_context : bool
        Only include files from the dataset in the context
    context_source : ContextSource
        Context given to the model
    config : Annotated[Config, config_option_skip_non_existing]
        Configuration.

    Raises
    ------
    typer.BadParameter
        Raised when required option was not specified
    """
    db = Database(**config.get(Database), config=config)
    if db.lightrag:
        asyncio.run(db.initialize_lightrag())

    if context_source == ContextSource.image:
        answer = partial(answer_from_image, db, config)
    else:
        if llm_model_name is None:
            raise typer.BadParameter("--llm-model-name is required")
        model = init_model_from_config(llm_model_name.value, config)
        model.prepare_model()
        answer = partial(answer_question, db, model, context_source)

    datasets = list_datasets() if dataset == "all" else [dataset]
    entries = {name: load_dataset(name) for name in datasets}
    set_context(db, [e for name in datasets for e in entries[name]])

    test_cases = []
    for name in datasets:
        if only_context:
            set_context(db, entries[name])
        for entry in tqdm.tqdm(entries[name], desc=name):
            test_cases.append(answer(entry))

    with open(test_file, "w", encoding="utf-8") as f:
        json.dump(test_cases, f, indent=4)


@CLICommand([])
def run_inference_all(
    context_sources: list[ContextSource],
    llm_model_name: ModelNames = None,
    dataset: str = "all",
    result_dir: Path = Path(""),
    database_location: Path = Path("db"),
    config: Path = Path("llm-analysis.toml"),
):
    """
    Collects responses for multiple context sources in parallel,
    one process per source.

    Parameters
    ----------
    context_sources : list[ContextSource]
        Contexts given to the model
    llm_model_name : ModelNames
        Name of the model used for generation
    dataset : str
        Name of the dataset
    result_dir : Path
        Path to the directory where test cases will be saved
    database_location : Path
        Path to the database with dataset documents
    config : Path
        Configuration.

    Raises
    ------
    RuntimeError
        Raised when inference for any context source failed
    """
    result_dir.mkdir(exist_ok=True, parents=True)
    model = (
        ["--llm-model-name", llm_model_name.value] if llm_model_name else []
    )
    with tempfile.TemporaryDirectory() as tmp:
        processes = {}
        for position, source in enumerate(context_sources):
            db_copy = Path(tmp) / source.value
            shutil.copytree(
                database_location,
                db_copy,
                ignore=shutil.ignore_patterns(".lock"),
            )
            processes[source.value] = subprocess.Popen(
                [
                    sys.executable,
                    "-m",
                    "llm_document_analysis.evaluation.evaluate",
                    "run_inference",
                    *model,
                    "--dataset",
                    dataset,
                    "--context-source",
                    source.value,
                    "--test-file",
                    str(result_dir / f"{source.value}.json"),
                    "--database-location",
                    str(db_copy),
                    "--config",
                    str(config),
                ],
                env=os.environ | {"TQDM_POSITION": str(position)},
            )
        failed = [s for s, p in processes.items() if p.wait() != 0]
    if failed:
        raise RuntimeError(f"Inference failed for: {', '.join(failed)}")
