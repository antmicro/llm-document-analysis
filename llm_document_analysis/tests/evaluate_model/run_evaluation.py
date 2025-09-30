# Copyright (c) 2026 Antmicro <www.antmicro.com>
#
# SPDX-License-Identifier: Apache-2.0


"""
Script for evaluating model predictions.
"""

import json
import os
import random
import subprocess
import tempfile
from itertools import groupby
from pathlib import Path
from typing import Annotated, Iterable, List, Optional, Tuple

import numpy as np
import tqdm
import typer
from kenning.core.dataset import Dataset
from kenning.core.measurements import Measurements, MeasurementsCollector
from kenning.report.markdown_report import MarkdownReport

from llm_document_analysis.chat.llms.base import ChatModel
from llm_document_analysis.chat.llms.model_registry import (
    init_model_from_config,
)
from llm_document_analysis.cli import (
    CLICommand,
    config_option,
    config_option_skip_non_existing,
    create_group_and_app,
)
from llm_document_analysis.config import Config
from llm_document_analysis.db import Database, DocumentInsertQueryDB
from llm_document_analysis.extract.formats import Table
from llm_document_analysis.extract.scraping import (
    ensure_nltk_corpus,
    expand_patterns,
)
from llm_document_analysis.retrieval.base import Retriever
from llm_document_analysis.retrieval.encoders.base import Encoder
from llm_document_analysis.retrieval.rerankers.base import Reranker
from llm_document_analysis.retrieval.storage.entry import (
    ChatDocumentInsertQuery,
)
from llm_document_analysis.tests.evaluate_model.dataset import (
    DocumentAnalysisDataset,
)
from llm_document_analysis.utils.dataset.loader import (
    DatasetLoader,
)
from llm_document_analysis.utils.dataset.strategies import (
    SimpleQuestionStrategy,
    TableExtraction,
    TableQuestionAnswer,
)
from llm_document_analysis.utils.global_types import (
    ModelNames,
    SourceTypes,
)
from llm_document_analysis.utils.logger import Logger
from llm_document_analysis.website.website import Website

LOCAL_ID = "local"


def scrap_test_docs(db_location: str) -> Database:
    """
    Scrapes sample documents and adds them to the test database.

    Parameters
    ----------
    db_location : str
        Path to the folder where database is or will be stored

    Returns
    -------
    Database
        Database for for adding new documents
    """
    # Clear database
    if os.path.exists(db_location):
        os.system(f"rm -rf {db_location}")
        Logger.info("Cleared database")

    db = Database(db_location)

    sources = ["./llm_document_analysis/tests/evaluate_model/docs/*.txt"]

    for source in tqdm.tqdm(expand_patterns(sources)):
        doc_id = db.add_document(
            DocumentInsertQueryDB(
                path=str(source),
                name=source.name,
                source_type=SourceTypes.SPHINX_TEXT,
                tag="",
                owner_id=LOCAL_ID,
            )
        )
        db.add_chat_document(
            ChatDocumentInsertQuery(
                doc_id=doc_id,
                chat_id=LOCAL_ID,
                added_by=LOCAL_ID,
                context=True,
            )
        )

    Logger.info("Loaded paragraphs")

    return db


def get_dataset(
    dataset: Dataset,
    questions: Optional[int] = None,
) -> Tuple[List[str], List[str]]:
    """
    Loads questions and model answers from the dataset.

    Parameters
    ----------
    dataset: Dataset
        Dataset to load
    questions: Optional[int]
        How many prompts should be included in the evaluation.
        All prompts are included by default.

    Returns
    -------
    Tuple[List[str],List[str]]
        Questions and model answers
    """
    dataset = DocumentAnalysisDataset(root=Path("./build/dataset/"))
    prompts, model_answers = dataset.get_data()
    prompts = prompts[0]
    model_answers = model_answers[0]

    if not questions or questions > len(prompts):
        questions = len(prompts)
    else:
        # Select random prompts
        ids = random.sample(range(len(prompts)), questions)
        prompts = [prompts[i] for i in range(len(prompts)) if i in ids]
        model_answers = [
            model_answers[i] for i in range(len(model_answers)) if i in ids
        ]

    return prompts, model_answers


def scrap_dataset_tables(
    db: Database,
    entries: Iterable[TableQuestionAnswer],
    table_renderer: Table.RendererFunc,
):
    """
    Scraps sample tables and adds them to the test database.

    Parameters
    ----------
    db : Database
        Database to add new documents
    entries : Iterable[TableQuestionAnswer]
        Entries of the dataset
    table_renderer : Table.RendererFunc
        Table renderer for certain in-document table representation
    """
    for entry in entries:
        with tempfile.NamedTemporaryFile(delete=True, mode="w+") as file:
            file.write(
                entry.table.description
                + "\n\n"
                + table_renderer(entry.table.table)
            )
            file.seek(0)
            doc_id = db.add_document(
                DocumentInsertQueryDB(
                    path=file.name,
                    name=Path(file.name).name,
                    source_type=SourceTypes.RAW,
                    tag="",
                    owner_id=LOCAL_ID,
                )
            )
            db.add_chat_document(
                ChatDocumentInsertQuery(
                    doc_id=doc_id,
                    chat_id=LOCAL_ID,
                    added_by=LOCAL_ID,
                    context=False,
                )
            )

            entry.table.name = file.name
            entry.table.doc_id = doc_id


def generate_response(llm: ChatModel, prompt: str, db: Database) -> str:
    """
    Generates single response from a single prompt.

    Parameters
    ----------
    llm : ChatModel
        Chat model to prompt
    prompt : str
        Query for the model
    db : Database
        Database for context extraction

    Returns
    -------
    str
        Response of the model
    """
    paragraphs, _, _ = db.query(prompt, chat_id=LOCAL_ID, limit=5)
    context = [p.format() for p in paragraphs]
    response, _, _ = llm.generate([prompt], context=context)
    if type(response[0]) is tuple:
        return response[0][1]
    return response[0]


def get_context(
    db: Database,
    prompts: List[str],
) -> List[List[str]]:
    """
    Retrieves context for the list of prompts.

    Parameters
    ----------
    db : Database
        Database used to query documents
    prompts: List[str]
        Prompts for the model

    Returns
    -------
    List[List[str]]
        Retrieved context to be added to the queries
    """
    context = []
    for prompt in prompts:
        paragraphs, _, _ = db.query(prompt, chat_id=LOCAL_ID, limit=5)
        str_context = [p.format() for p in paragraphs]
        context.append(str_context)

    return context


def generate_kenning_report(
    report_path: Path,
    measurements: List[Path],
    title: str,
    output_html_directory: Optional[Path] = None,
):
    """
    Uses Kenning to generate HTML report based on the data.

    Parameters
    ----------
    report_path : Path
        Path to the folder where the generated report will be saved
    measurements : List[Path]
        List of paths to JSON files with collected data
    title : str
        Name for the report
    output_html_directory : Optional[Path]
        Path to the HTML-rendered report
    """
    report_path.mkdir(parents=True, exist_ok=True)
    sphinx_path = report_path / "report.md"
    img_path = report_path / "img"
    img_path.mkdir(parents=True, exist_ok=True)

    report = MarkdownReport(
        measurements=measurements,
        report_name=title,
        report_path=sphinx_path,
        root_dir=report_path,
        img_dir=img_path,
        to_html=output_html_directory,
    )
    report.generate_report(command=[])
    Logger.info(f"Evaluation report saved to {output_html_directory}")


@CLICommand([Encoder, Reranker, Retriever, Database, ChatModel, type(Logger)])
def test_model(
    llm_model_name: ModelNames,
    report_path: Path,
    measurements_path: Path,
    output_html_directory: Optional[Path] = None,
    questions: Optional[int] = None,
    config: Annotated[Config, config_option] = "llm-analysis.toml",
):
    """
    Evaluates responses to the prompts provided in the dataset.

    Parameters
    ----------
    llm_model_name : ModelNames
        Name of the model
    report_path : Path
        Path to the folder where the generated report will be saved
    measurements_path : Path
        Path to the file where collected measurements will be saved
    output_html_directory : Optional[Path]
        Path to the HTML-rendered report
    questions: Optional[int]
        How many prompts should be included in the evaluation.
        All prompts are included by default.
    config : Annotated[Config, config_option]
        Configuration.

    Raises
    ------
    typer.BadParameter
        Raised when required option was not specified
    """
    Logger.setLevel(config.get(type(Logger)).get("verbosity", "WARN"))
    if llm_model_name is None:
        raise typer.BadParameter("--llm-model-name is required")

    Logger.info(f"Evaluating {llm_model_name} using Kenning...")

    db_location = config.get(Database).get("location", "db")
    db = scrap_test_docs(db_location)
    config = Website.attach_web_config(config)

    dataset = DocumentAnalysisDataset(root=Path("./build/dataset/"))
    prompts, model_answers = get_dataset(dataset, questions)

    # Prepare model
    llm = init_model_from_config(llm_model_name.value, config)

    ensure_nltk_corpus()
    llm.prepare_model()

    # Test the model on the dataset
    responses = []
    for prompt, answer in zip(prompts, model_answers):
        response = [generate_response(llm, prompt, db)]
        responses.append(str(response))

        Logger.info(f"Expected: {answer}")
        Logger.info(f"{str(response)} \n")

    # Evaluate the responses and generate report
    measurements = dataset.evaluate(responses, model_answers)
    measurements.data["model_name"] = llm_model_name.value
    measurements.data["report_name"] = "Report"
    measurements.data["report_name_simple"] = "Report"

    MeasurementsCollector.measurements += measurements
    MeasurementsCollector.save_measurements(measurements_path)

    title = f"Evaluation report for {llm_model_name.value}"
    generate_kenning_report(
        report_path=report_path,
        output_html_directory=output_html_directory,
        measurements_path=measurements_path,
        title=title,
    )


@CLICommand([Encoder, Reranker, Retriever, ChatModel, type(Logger), Database])
def compare_models(
    llm_model_names: Optional[List[ModelNames]] = None,
    report_path: Path = Path("./docs/evaluation"),
    measurements_path: Path = Path("./measurements.json"),
    output_html_directory: Optional[Path] = None,
    questions: Optional[int] = None,
    config_path: Optional[Path] = None,
    config: Annotated[Config, config_option] = "llm-analysis.toml",
):
    """
    Compares performance of multiple models.

    Parameters
    ----------
    llm_model_names : Optional[List[ModelNames]]
        Names of the models
    report_path : Path
        Path to the folder where the generated report will be saved
    measurements_path : Path
        Path to the file where collected measurements will be saved
    output_html_directory : Optional[Path]
        Path to the HTML-rendered report
    questions: Optional[int]
        How many prompts should be included in the evaluation.
        All prompts are included by default.
    config_path : Optional[Path]
        Path to the config file
    config : Annotated[Config, config_option]
        Configuration.

    Raises
    ------
    typer.BadParameter
        Raised when required option was not specified
    """
    if llm_model_names is None:
        raise typer.BadParameter("--llm-model-names is required")

    names = [name.value for name in llm_model_names]
    Logger.info(f"Evaluating {', '.join(names)} using Kenning...")

    dataset = DocumentAnalysisDataset(root=Path("./build/dataset/"))
    prompts, model_answers = get_dataset(dataset, questions)

    db_location = config.get(Database).get("location", "db")
    db = scrap_test_docs(db_location)
    context = get_context(db, prompts)

    data = {"prompts": prompts, "context": context}
    with open("input.json", "w") as file:
        json.dump(data, file, ensure_ascii=False)

    # Test each model in separate process
    measurement_files = []
    measurements_path.mkdir(parents=True, exist_ok=True)
    for name in names:
        command = f"python3 -m llm_document_analysis.tests.evaluate_model.run_model run_model --config {config_path} {name}"  # noqa: E501

        with subprocess.Popen(
            command,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            shell=True,
        ) as process:
            for line in process.stdout:
                print(str(line, "utf-8"), end="")

        with open("output.json") as file:
            result = json.load(file)

        measurements = Measurements()
        measurements.update_measurements(
            dataset.evaluate(result["responses"], model_answers)
        )
        measurements.add_measurement("model_name", name, lambda: str())
        measurements.add_measurement("report_name", "Report", lambda: str())
        measurements.add_measurement(
            "report_name_simple", "Report", lambda: str()
        )

        for measurement in result["performance"]:
            measurements.update_measurements(measurement)

        path = measurements_path / f"{name}.json"
        MeasurementsCollector.clear()
        MeasurementsCollector.measurements = measurements
        MeasurementsCollector.save_measurements(path)
        measurement_files.append(path)

    # Remove temporary files
    if os.path.exists("input.json"):
        os.remove("input.json")
    if os.path.exists("output.json"):
        os.remove("output.json")

    title = f"Evaluation report for {', '.join(names)}"
    generate_kenning_report(
        report_path=report_path,
        measurements=measurement_files,
        output_html_directory=output_html_directory,
        title=title,
    )


group, app = create_group_and_app(__name__)


class EvaluationScore:
    """Score of question-answer pair."""

    def __init__(
        self,
        cross_encoder_score: float = 0.0,
        colbert: float = 0.0,
        dense: float = 0.0,
        sparse: float = 0.0,
        sparse_dense: float = 0.0,
        colbert_sparse_dense: float = 0.0,
    ):
        self.cross_encoder_score = cross_encoder_score
        self.colbert = colbert
        self.dense = dense
        self.sparse = sparse
        self.sparse_dense = sparse_dense
        self.colbert_sparse_dense = colbert_sparse_dense

    def __repr__(self):
        """Representation of score."""
        return "\n".join([f"  {k}: {v}" for k, v in vars(self).items()])

    def __add__(self, other: "EvaluationScore"):
        """Adds two collection of scores."""
        new = EvaluationScore()
        for a in vars(new):
            setattr(new, a, getattr(self, a, 0.0) + getattr(other, a, 0.0))
        return new

    def __truediv__(self, other: int):
        """Divides scores by an integer."""
        new = EvaluationScore()
        for a in vars(new):
            self_value = getattr(self, a, 0.0)
            setattr(new, a, self_value / other)
        return new

    @classmethod
    def from_pair(
        cls, actual: str, expected: str, retriever: Retriever
    ) -> "EvaluationScore":
        """Evaluates question-answer pair scores."""
        # Reranker
        cross_encoder_score = retriever.rank.score([(expected, actual)])[0]

        # Encoder
        scores = retriever.enc.model.compute_score([(expected, actual)])
        scores = {k.replace("+", "_"): v[0] for k, v in scores.items()}

        return cls(cross_encoder_score=cross_encoder_score, **scores)


@CLICommand([Encoder, Reranker, Retriever, ChatModel, type(Logger)])
def prompts_with_tables(
    llm_model_name: ModelNames,
    table_format: Table.Format = Table.Format.HTML,
    config: Annotated[
        Config, config_option_skip_non_existing
    ] = "llm-analysis.toml",
):
    """
    Asks question to the model with a tabular context.

    Parameters
    ----------
    llm_model_name : ModelNames
        Name of the model
    config : Annotated[Config, config_option]
        Configuration.

    Raises
    ------
    typer.BadParameter
        Raised when required option was not specified
    """
    if llm_model_name is None:
        raise typer.BadParameter("--llm-model-name is required")

    config = Website.attach_web_config(config)

    # Load the dataset
    loader = DatasetLoader()
    loader.add_source(
        "llm_document_analysis/tests/evaluate_model/data/tables.yml"
    )
    loader.current_dataset = "table_dataset"
    entries = list(loader.parse(TableExtraction()))
    table_renderer = Table.get_table_renderer(table_format)

    # Create the database
    db = Database(":memory:", config=config)

    scrap_dataset_tables(db, entries, table_renderer)

    # Prepare model
    llm = init_model_from_config(llm_model_name.value, config)
    ensure_nltk_corpus()
    llm.prepare_model()

    averaged_scores = []
    for table, entries in groupby(entries, key=lambda x: x.table):
        db.add_chat_context_document(chat_id=LOCAL_ID, doc_id=table.doc_id)
        print(f"Description: {table.description}\n")
        print(f"Content:\n{table_renderer(table.table)}")

        scores = []
        for i, entry in enumerate(entries):
            response = generate_response(llm, entry.question, db)
            scores.append(
                EvaluationScore.from_pair(
                    response, str(entry.answer), db.retriever
                )
            )
            print(f"{i + 1}. {entry.question}\n")
            print(f"Response: {response}\n")
            print(f"Expected: {entry.answer}\n")
            print(f"Score:\n{scores[-1]}")
            print("-" * 50 + "\n")

        score = np.mean(scores)
        averaged_scores.append(score)
        print(f"\nAverage table score:\n{score}")
        print("\n" + ("=" * 50) + "\n")

        db.remove_chat_context_document(chat_id=LOCAL_ID, doc_id=table.doc_id)

    score = np.mean(averaged_scores)
    print(f"SUMMARY:\n{score}")


@CLICommand([Encoder, Reranker, Retriever, Database, ChatModel, type(Logger)])
def query_components_specification(
    llm_model_name: ModelNames,
    llm_quantization: str = None,
    split_nodes: bool = False,
    config: Annotated[Config, config_option] = "llm-analysis.toml",
):
    """
    Asks question about components from Visual System Designer..

    Parameters
    ----------
    llm_model_name : ModelNames
        Name of the model
    split_nodes : bool
        Whether to split nodes into separate paragraphs
    config : Annotated[Config, config_option]
        Configuration.

    Raises
    ------
    typer.BadParameter
        Raised when required option was not specified
    """
    if llm_model_name is None:
        raise typer.BadParameter("--llm-model-name is required")

    config = Website.attach_web_config(config)

    # Prepare model
    llm = init_model_from_config(llm_model_name.value, config=config)
    ensure_nltk_corpus()
    llm.prepare_model()

    # Load the dataset
    loader = DatasetLoader()
    loader.add_source(
        "llm_document_analysis/tests/evaluate_model/data/components-specification.yml"
    )
    loader.current_dataset = "components-specification"

    db = Database(**(config.get(Database)), config=config)

    scores = []
    # Go through each question
    for i, entry in enumerate(loader.parse(SimpleQuestionStrategy())):
        response = generate_response(llm, entry.question, db)
        scores.append(
            EvaluationScore.from_pair(
                response, str(entry.answer), db.retriever
            )
        )
        print(f"{i + 1}. {entry.question}\n")
        print(f"Response: {response}\n")
        print(f"Expected: {entry.answer}")
        print(f"Score:\n{scores[-1]}")
        print("\n" + ("-" * 50) + "\n")

    print(f"SUMMARY:\n{np.mean(scores)}")


if __name__ == "__main__":
    app()
