# Copyright (c) 2026 Antmicro <www.antmicro.com>
#
# SPDX-License-Identifier: Apache-2.0


"""
Module for testing models on PDF documents.
"""

import asyncio
import json
import subprocess
import time
from collections import Counter
from enum import Enum
from functools import partial
from pathlib import Path
from typing import Annotated, Optional

import json_repair
import tiktoken
import typer
import yaml
from matplotlib.axes import Axes
from matplotlib.pyplot import close, subplots
from pandas import DataFrame
from seaborn import barplot, heatmap, light_palette

from llm_document_analysis.chat.llms.base import ChatModel
from llm_document_analysis.chat.llms.model_registry import (
    init_model_from_config,
)
from llm_document_analysis.cli import (
    LOCAL_ID,
    CLICommand,
    config_option_skip_non_existing,
    create_group_and_app,
)
from llm_document_analysis.config import Config, Recommended
from llm_document_analysis.db import Database
from llm_document_analysis.evaluation.metrics import (
    GRADES,
    ComparisonMetric,
    comparison_prompt,
    grading_prompt,
)
from llm_document_analysis.extract.formats import Document, SourcedParagraph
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
        paragraphs = []
        for name in get_source_names(entry):
            paragraphs.extend(get_document(db, name).entries)
        return question, paragraphs, False

    keywords = model.extract_keywords(question) if db.filtering else {}
    if db.lightrag:
        prompt, paragraphs = asyncio.run(
            db.graph_query(question, LOCAL_ID, keywords)
        )
        return prompt, paragraphs, True
    paragraphs, _, _ = db.query(question, 5, LOCAL_ID, keywords=keywords)
    return question, list(paragraphs), False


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

    return {
        "input": entry["question"],
        "actual_output": response,
        "expected_output": entry["answer"],
        "retrieval_context": [p.model_dump(mode="json") for p in paragraphs],
        "expected_sources": get_source_names(entry),
        "retrieval_time": retrieval_time,
        "llm_time": llm_time,
        "total_time": time.time() - start_time,
    }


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

    return {
        "input": entry["question"],
        "actual_output": response,
        "expected_output": entry["answer"],
        "retrieval_context": [],
        "expected_sources": sources,
        "retrieval_time": 0,
        "llm_time": llm_time,
        "total_time": llm_time,
    }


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
    Saves prepared test cases in YAML format.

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

    datasets = (
        [f.stem for f in Path("dataset").iterdir() if f.is_dir()]
        if dataset == "all"
        else [dataset]
    )

    entries = {dataset: load_dataset(dataset) for dataset in datasets}
    all_entries = []
    for dataset in datasets:
        all_entries.extend(entries[dataset])
    set_context(db, all_entries)

    test_cases = []
    for dataset in datasets:
        if only_context:
            set_context(db, entries[dataset])
        for entry in entries[dataset]:
            test_cases.append(answer(entry))

    with open(test_file, "w", encoding="utf-8") as f:
        json.dump(test_cases, f, indent=4)


@CLICommand([])
def retrieval(
    test_dir: Path,
    plot_file: Path = Path("retrieval.png"),
    tokenize: bool = False,
    order: Optional[Path] = None,
):
    """
    Calculates context precision and recall to evaluate retrieval quality.

    Parameters
    ----------
    test_dir : Path
        Path to the directory with test cases
    plot_file : Path
        Path to the file where the plot will be saved
    tokenize : bool
        Calculate metrics based on tokens, not documents.
    order : Optional[Path]
        Path to the JSON file listing models in correct order
    """
    if order:
        with open(order) as f:
            order_list = json.load(f)
    else:
        order_list = None

    results = {}
    plot_results = DataFrame(
        columns=["prompt", "model", "score", "metric"],
        dtype=int,
    )
    encoding = tiktoken.get_encoding("cl100k_base")

    for test_file in test_dir.iterdir():
        if test_file.suffix != ".json":
            continue
        with open(test_file, "rt", encoding="utf-8") as f:
            test_cases = json.load(f)
        results[test_file.stem] = []
        for case in test_cases:
            if tokenize:
                prompt = set(encoding.encode(case["input"]))
                expected = set(encoding.encode(case["expected_output"]))
                sentences = [
                    " ".join(entry["sentences"])
                    for entry in case["retrieval_context"]
                ]
                actual = set(encoding.encode("\n".join(sentences)))
                prompt_recall = len(prompt & actual) / len(prompt)
                expected_recall = len(expected & actual) / len(expected)
                plot_results.loc[len(plot_results)] = {
                    "prompt": case["input"],
                    "model": test_file.stem,
                    "score": prompt_recall,
                    "metric": "prompt",
                }
                plot_results.loc[len(plot_results)] = {
                    "prompt": case["input"],
                    "model": test_file.stem,
                    "score": expected_recall,
                    "metric": "expected response",
                }
            else:
                expected = set(case["expected_sources"])
                actual = set(
                    [entry["filename"] for entry in case["retrieval_context"]]
                )
                precision = len(expected & actual) / len(actual)
                recall = len(expected & actual) / len(expected)
                f1 = (
                    2 * precision * recall / (precision + recall)
                    if precision + recall > 0
                    else 0
                )
                plot_results.loc[len(plot_results)] = {
                    "prompt": case["input"],
                    "model": test_file.stem,
                    "score": precision,
                    "metric": "precision",
                }
                plot_results.loc[len(plot_results)] = {
                    "prompt": case["input"],
                    "model": test_file.stem,
                    "score": recall,
                    "metric": "recall",
                }
                plot_results.loc[len(plot_results)] = {
                    "prompt": case["input"],
                    "model": test_file.stem,
                    "score": f1,
                    "metric": "f1",
                }

    fig, ax = subplots(figsize=(10, 8))
    barplot(
        data=plot_results,
        x="model",
        y="score",
        hue="metric",
        order=order_list,
    )
    name = "token" if tokenize else "document"
    metric = " recall" if tokenize else ""
    ax.set_title(f"Retrieval quality: {name}-level{metric}")
    ax.set_ylim(0, 1)
    fig.tight_layout()
    fig.savefig(plot_file)
    close(fig)


@CLICommand([])
def time_plots(
    test_dir: Path,
    plot_file: Path = Path("time.png"),
    order: Optional[Path] = None,
):
    """
    Draws plots visualizing inference time.

    Parameters
    ----------
    test_dir : Path
        Path to the directory with test cases
    plot_file : Path
        Path to the file where the plot will be saved
    order : Optional[Path]
        Path to the JSON file listing models in correct order
    """
    if order:
        with open(order) as f:
            order_list = json.load(f)
    else:
        order_list = None

    plot_results = DataFrame(
        columns=["prompt", "model", "time [s]", "metric"],
        dtype=int,
    )
    for test_file in test_dir.iterdir():
        if test_file.suffix != ".json":
            continue
        with open(test_file, "rt", encoding="utf-8") as f:
            test_cases = json.load(f)
        for case in test_cases:
            plot_results.loc[len(plot_results)] = {
                "prompt": case["input"],
                "model": test_file.stem,
                "time [s]": case["retrieval_time"],
                "metric": "retrieval time",
            }
            plot_results.loc[len(plot_results)] = {
                "prompt": case["input"],
                "model": test_file.stem,
                "time [s]": case["llm_time"],
                "metric": "LLM time",
            }
            plot_results.loc[len(plot_results)] = {
                "prompt": case["input"],
                "model": test_file.stem,
                "time [s]": case["total_time"],
                "metric": "total time",
            }

    fig, ax = subplots(figsize=(10, 8))
    barplot(
        data=plot_results,
        x="model",
        y="time [s]",
        hue="metric",
        order=order_list,
    )
    ax.set_title("Inference time")
    fig.tight_layout()
    fig.savefig(plot_file)
    close(fig)


@CLICommand([])
def time_comparison(
    test_dir_1: Path,
    test_dir_2: Path,
    time_plot_file: Path = Path("time.png"),
    token_plot_file: Path = Path("tokens.png"),
    order: Optional[Path] = None,
):
    """
    Draws plots visualizing inference time and token usage
    for pairs of models within two test directories.

    Parameters
    ----------
    test_dir_1 : Path
        Path to the directory with test cases
    test_dir_2 : Path
        Path to the directory with test cases
    time_plot_file : Path
        Path to the file where the plot will be saved
    token_plot_file : Path
        Path to the file where the plot will be saved
    order : Optional[Path]
        Path to the JSON file listing models in correct order
    """
    if order:
        with open(order) as f:
            order_list = json.load(f)
    else:
        order_list = None

    encoding = tiktoken.get_encoding("cl100k_base")

    time_results = DataFrame(
        columns=["prompt", "model", "time [s]", "version"],
        dtype=int,
    )
    token_results = DataFrame(
        columns=["prompt", "model", "token count", "version"],
        dtype=int,
    )
    for test_file in test_dir_1.iterdir():
        if test_file.suffix != ".json":
            continue
        test_file_2 = test_dir_2 / test_file.name
        with open(test_file, "rt", encoding="utf-8") as f:
            test_cases_1 = json.load(f)
        with open(test_file_2, "rt", encoding="utf-8") as f:
            test_cases_2 = json.load(f)
        for case1, case2 in zip(test_cases_1, test_cases_2):
            time_results.loc[len(time_results)] = {
                "prompt": case1["input"],
                "model": test_file.stem,
                "time [s]": case1["llm_time"],
                "version": "reasoning off",
            }
            time_results.loc[len(time_results)] = {
                "prompt": case1["input"],
                "model": test_file.stem,
                "time [s]": case2["llm_time"],
                "version": "reasoning on",
            }
            token_results.loc[len(token_results)] = {
                "prompt": case1["input"],
                "model": test_file.stem,
                "token count": len(encoding.encode(case1["actual_output"])),
                "version": "response: reasoning off",
            }
            if "</think>" in case2["actual_output"]:
                reasoning, response = case2["actual_output"].split("</think>")
            else:
                print("no token!")
                continue
            token_results.loc[len(token_results)] = {
                "prompt": case1["input"],
                "model": test_file.stem,
                "token count": len(encoding.encode(response)),
                "version": "response: reasoning on",
            }
            token_results.loc[len(token_results)] = {
                "prompt": case1["input"],
                "model": test_file.stem,
                "token count": len(encoding.encode(reasoning)),
                "version": "reasoning",
            }

    fig, ax = subplots(figsize=(10, 8))
    barplot(
        data=time_results,
        x="model",
        y="time [s]",
        hue="version",
        order=order_list,
    )
    ax.set_title("LLM inference time")
    fig.tight_layout()
    fig.savefig(time_plot_file)
    close(fig)

    fig, ax = subplots(figsize=(10, 8))
    barplot(
        data=token_results,
        x="model",
        y="token count",
        hue="version",
        order=order_list,
    )
    ax.set_title("Token usage")
    fig.tight_layout()
    fig.savefig(token_plot_file)
    close(fig)


@CLICommand([])
def comparison(
    judge_model_name: Annotated[
        ModelNames, Recommended(ModelNames.MISTRAL)
    ] = None,
    test_files: list[Path] = [],
    metric: ComparisonMetric = ComparisonMetric.correctness,
    result_file: Path = Path("result.json"),
    config: Annotated[
        Config, config_option_skip_non_existing
    ] = "llm-analysis.toml",
):
    """
    Evaluates multiple responses to each query and chooses the winner.

    Parameters
    ----------
    judge_model_name : Annotated[ModelNames, Recommended(ModelNames.MISTRAL)]
        Name of the model used for evaluation
    test_files : list[Path]
        Paths to the files with test cases
    metric : ComparisonMetric
        Metric used to evaluate responses
    result_file : Path
        Path to the file where results will be saved
    config : Annotated[Config, config_option_skip_non_existing]
        Configuration.

    Raises
    ------
    typer.BadParameter
        Raised when required option was not specified
    ValueError
        Raised when trying to compare responses to different answers
    """
    if not judge_model_name:
        raise typer.BadParameter("--judge-model-name is required")
    if not test_files or len(test_files) != 2:
        raise typer.BadParameter("two --test-files arguments are required")

    judge = init_model_from_config(judge_model_name.value, config)
    judge.prepare_model()

    data = []
    models = []
    for test_file in test_files:
        with open(test_file, "rt", encoding="utf-8") as f:
            test_cases = json.load(f)

        for i, case in enumerate(test_cases):
            if "</think>" in case["actual_output"]:
                response = case["actual_output"].split("</think>")[-1]
                case.update({"actual_output": response})
                test_cases[i] = case

        data.append(test_cases)
        models.append(test_file.stem)

    results = []
    for case1, case2 in zip(data[0], data[1]):
        if case1["input"] != case2["input"]:
            raise ValueError("input must be the same for test cases")
        if case1["expected_output"] != case2["expected_output"]:
            raise ValueError("expected answer must be the same for test cases")

        query = comparison_prompt.format(
            metric=metric,
            question=case1["input"],
            expected_response=case1["expected_output"],
            answer1=case1["actual_output"],
            answer2=case2["actual_output"],
        )

        response, _, _ = asyncio.run(
            judge.generate(
                query,
                context=[],
                history=None,
                raw=True,
                temperature=0,
            )
        )
        results.append(json_repair.loads(response))

    result = {
        "models": models,
        "results": results,
        "metric": metric,
    }

    with open(result_file, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=4)


@CLICommand([])
def grade(
    judge_model_name: Annotated[
        ModelNames, Recommended(ModelNames.MISTRAL)
    ] = None,
    test_file: Path = Path("test.json"),
    result_file: Path = Path("grades.json"),
    config: Annotated[
        Config, config_option_skip_non_existing
    ] = "llm-analysis.toml",
):
    """
    Uses LLM-as-a-judge to grade each answer against ground truth.

    Parameters
    ----------
    judge_model_name : Annotated[ModelNames, Recommended(ModelNames.MISTRAL)]
        Name of the model used for evaluation
    test_file : Path
        Path to the file with test cases
    result_file : Path
        Path to the file where grades will be saved
    config : Annotated[Config, config_option_skip_non_existing]
        Configuration.

    Raises
    ------
    typer.BadParameter
        Raised when required option was not specified
    """
    if not judge_model_name:
        raise typer.BadParameter("--judge-model-name is required")

    judge = init_model_from_config(judge_model_name.value, config)
    judge.prepare_model()

    with open(test_file, "rt", encoding="utf-8") as f:
        test_cases = json.load(f)

    results = []
    for case in test_cases:
        answer = case["actual_output"].split("</think>")[-1]
        query = grading_prompt.format(
            question=case["input"],
            expected_response=case["expected_output"],
            answer=answer,
        )
        response, _, _ = judge.generate(
            query,
            context=[],
            history=None,
            raw=True,
            temperature=0,
        )
        verdict = json_repair.loads(response)
        if not isinstance(verdict, dict):
            verdict = {}
        results.append(
            {
                "input": case["input"],
                "expected_output": case["expected_output"],
                "actual_output": answer,
                "expected_sources": case["expected_sources"],
                "grade": verdict.get("grade"),
                "reasoning": verdict.get("reasoning"),
            }
        )

    counts = Counter(result["grade"] for result in results)
    score = sum(GRADES.get(result["grade"], 0) for result in results)
    score /= len(results)
    print(f"{test_file.stem}: score {score:.2f}, {dict(counts)}")

    result = {
        "test_file": str(test_file),
        "score": score,
        "counts": counts,
        "results": results,
    }
    with open(result_file, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=4)


@CLICommand([])
def compare_all(
    test_dir: Path,
    judge_model_name: list[str] = [],
    result_dir: Path = Path(""),
    config: Path = Path("scripts/configs/llm-analysis.toml"),
):
    """
    Evaluates multiple responses to each query and chooses the winner.

    Parameters
    ----------
    test_dir : Path
        Paths to the directory with test cases
    judge_model_name : list[str]
        Name of the model used for evaluation
    result_dir : Path
        Path to the directory with evaluation results
    config : Path
        Configuration.
    """
    result_dir.mkdir(exist_ok=True, parents=True)
    for metric in ComparisonMetric:
        metric = metric.name
        for model1 in test_dir.iterdir():
            for model2 in test_dir.iterdir():
                if model1 == model2:
                    continue
                if model1.suffix != ".json" or model2.suffix != ".json":
                    continue
                for judge in judge_model_name:
                    result_file = Path(
                        result_dir
                        / f"{model1.stem}_{model2.stem}_{metric}_{judge}.json"
                    )
                    command = (
                        f"python3 -m llm_document_analysis.evaluation.evaluate"
                        f" comparison --judge-model-name {judge}"
                        f" --test-files {model1} --test-files {model2}"
                        f" --metric {metric} --result-file {result_file}"
                        f" --config {config}"
                    )
                    subprocess.run(command, shell=True)


@CLICommand([])
def compare_equivalent(
    test_dir_1: Path,
    test_dir_2: Path,
    judge_model_name: list[str] = [],
    result_dir: Path = Path(""),
    config: Path = Path("scripts/configs/llm-analysis.toml"),
):
    """
    Instead of comparing all models in one directory, takes two directories
    as parameters and compares models with the same between them.

    Parameters
    ----------
    test_dir_1 : Path
        Path to the directory with test cases
    test_dir_2 : Path
        Path to the directory with test cases
    judge_model_name : list[str]
        Name of the model used for evaluation
    result_dir : Path
        Path to the directory with evaluation results
    config : Path
        Configuration.
    """
    result_dir.mkdir(exist_ok=True, parents=True)
    for metric in ComparisonMetric:
        metric = metric.name
        for model1 in test_dir_1.iterdir():
            if model1.suffix != ".json":
                continue
            model2 = test_dir_2 / model1.name
            for judge in judge_model_name:
                result_file = Path(
                    result_dir / f"{model1.stem}_{metric}_{judge}_1.json"
                )
                command = (
                    f"python3 -m llm_document_analysis.evaluation.evaluate"
                    f" comparison --judge-model-name {judge}"
                    f" --test-files {model1} --test-files {model2}"
                    f" --metric {metric} --result-file {result_file}"
                    f" --config {config}"
                )
                subprocess.run(command, shell=True)
                result_file = Path(
                    result_dir / f"{model1.stem}_{metric}_{judge}_2.json"
                )
                command = (
                    f"python3 -m llm_document_analysis.evaluation.evaluate"
                    f" comparison --judge-model-name {judge}"
                    f" --test-files {model2} --test-files {model1}"
                    f" --metric {metric} --result-file {result_file}"
                    f" --config {config}"
                )
                subprocess.run(command, shell=True)


@CLICommand([])
def visualize(
    result_dir: Path,
    plot_dir: Path = Path("heatmaps/"),
    markdown: Optional[Path] = None,
    latex: Optional[Path] = None,
    order: Optional[Path] = None,
):
    """
    Aggregates results from JSON files by metric and model.
    Creates a heatmap with results for each metric.
    Optionally stores tables with results
    in markdown or LaTeX format.

    Parameters
    ----------
    result_dir : Path
        Path to the directory with evaluation results
    plot_dir : Path
        Path to the directory where heatmaps will be stored
    markdown : Optional[Path]
        Path to the file where markdown tables will be stored
    latex : Optional[Path]
        Path to the file where LaTeX tables will be stored
    order : Optional[Path]
        Path to the JSON file listing models in correct order
    """
    if order:
        with open(order) as f:
            order_list = json.load(f)
    else:
        order_list = None

    all_results = {}
    all_models = []

    for file in result_dir.iterdir():
        if file.suffix != ".json":
            continue
        with open(file, "rt", encoding="utf-8") as f:
            data = json.load(f)
        if set(data) != {"models", "results", "metric"}:
            print(f" File {file} is invalid, skipping")
            continue

        models = data["models"]
        results = data["results"]
        metric = data["metric"]

        draw = len([r["winner"] for r in results if r["winner"] == 0])
        win1 = len([r["winner"] for r in results if r["winner"] == 1])
        win2 = len([r["winner"] for r in results if r["winner"] == 2])

        # Add new models to each matrix
        for model in models:
            if model not in all_models:
                all_models.append(model)
                for metric, matrix in all_results.items():
                    matrix[model] = [(0, 0, 0)] * len(matrix)
                    matrix.loc[model] = [(0, 0, 0)] * len(matrix.columns)

        # Update matrix for the current metric
        if metric in all_results:
            prev_win1, prev_win2, prev_draw = all_results[metric].loc[
                models[0], models[1]
            ]
            win1 += prev_win1
            win2 += prev_win2
            draw += prev_draw
        else:
            matrix = DataFrame(
                [[(0, 0, 0) for _ in all_models] for _ in all_models],
                index=all_models,
                columns=all_models,
                dtype=object,
            )
            all_results[metric] = matrix

        all_results[metric].at[models[0], models[1]] = (win1, win2, draw)
        all_results[metric].at[models[1], models[0]] = (win2, win1, draw)

    plot_dir.mkdir(exist_ok=True, parents=True)
    markdown_str = ""
    latex_str = ""

    percentage_results = {}
    for metric, matrix in all_results.items():
        percentage_matrix = DataFrame(
            index=all_models,
            columns=all_models,
            dtype=float,
        )
        for row in all_models:
            for column in all_models:
                winner1, winner2, draw = matrix.loc[row, column]
                if winner1 + winner2 + draw == 0:
                    continue
                percentage1 = winner1 / (winner1 + winner2 + draw) * 100
                percentage2 = winner2 / (winner1 + winner2 + draw) * 100
                percentage_matrix.loc[row, column] = percentage1
                percentage_matrix.loc[column, row] = percentage2

        if metric == "correctness":
            fig, ax = subplots(figsize=(12, 10))
            if order_list:
                percentage_matrix = percentage_matrix.loc[
                    order_list, order_list
                ]
            draw_heatmap(percentage_matrix, "Win percentage: correctness", ax)
            fig.tight_layout()
            fig.savefig(Path(plot_dir / "correctness.png"))
            close(fig)
        else:
            percentage_results[metric] = percentage_matrix

        if markdown:
            markdown_str += (
                metric
                + "\n\n"
                + percentage_matrix.to_markdown(tablefmt="grid")
                + "\n\n"
            )
        if latex:
            latex_str += (
                percentage_matrix.to_latex(caption=metric, label=metric)
                + "\n\n"
            )

    if markdown:
        with open(markdown, "w", encoding="utf-8") as f:
            f.write(markdown_str)
    if latex:
        with open(latex, "w", encoding="utf-8") as f:
            f.write(latex_str)

    fig, axes = subplots(2, 2, figsize=(12, 11))
    for ax, (metric, matrix) in zip(axes.flat, percentage_results.items()):
        if order_list:
            matrix = matrix.loc[order_list, order_list]
        draw_heatmap(matrix, metric, ax)
    fig.suptitle("Win percentage", fontsize=18)
    fig.tight_layout()
    fig.savefig(Path(plot_dir / "other-metrics.png"))
    close(fig)


def draw_heatmap(matrix: DataFrame, title: str, ax: Axes):
    """
    Draws a heatmap on the provided axis.

    Parameters
    ----------
    matrix : DataFrame
        Data for the plot
    title : str
        Title for the plot
    ax : Axes
        Axis to draw the plot on
    """
    heatmap(
        matrix,
        vmin=0,
        vmax=100,
        annot=True,
        fmt=".1f",
        annot_kws={"size": 20},
        linewidth=0.5,
        linecolor="black",
        cmap=light_palette("seagreen", as_cmap=True),
        ax=ax,
    )
    ax.set_title(title, fontsize=16)
    ax.tick_params(axis="both", labelsize=12)
    ax.xaxis.tick_top()

    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_linewidth(0.5)
        spine.set_edgecolor("black")


@CLICommand([])
def human_eval(test_file: Path = Path("test.json")):
    """
    Convenience method for manually evaluating answer correctness.
    Prints test cases one by one and counts results.

    Parameters
    ----------
    test_file : Path
        Path to the file with test cases
    """
    with open(test_file, "rt", encoding="utf-8") as f:
        test_cases = json.load(f)

    correct = 0
    incorrect = 0
    for test_case in test_cases:
        print("QUESTION")
        print(test_case["input"])
        print("EXPECTED")
        print(test_case["expected_output"])
        print("ACTUAL")
        print(test_case["actual_output"])
        eval = input("CORRECT? y/n: ")
        if eval == "y":
            correct += 1
        else:
            incorrect += 1

    print("correct: ", correct)
    print("incorrect: ", incorrect)


group, app = create_group_and_app(__name__)

if __name__ == "__main__":
    app()
