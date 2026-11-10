# Copyright (c) 2026 Antmicro <www.antmicro.com>
#
# SPDX-License-Identifier: Apache-2.0


"""
Module evaluating model responses with LLM-as-a-judge.
"""

import asyncio
import json
import os
import subprocess
import sys
from collections import Counter
from pathlib import Path
from typing import Annotated

import json_repair
import tqdm
import typer

from llm_document_analysis.chat.llms.base import ChatModel
from llm_document_analysis.chat.llms.model_registry import (
    init_model_from_config,
)
from llm_document_analysis.cli import (
    CLICommand,
    config_option_skip_non_existing,
)
from llm_document_analysis.config import Config, Recommended
from llm_document_analysis.evaluation.metrics import (
    COMPARISON_METRICS,
    GRADES,
    ComparisonMetric,
    comparison_prompt,
    grading_prompt,
)
from llm_document_analysis.utils.global_types import ModelNames


def strip_reasoning(response: str) -> str:
    """
    Removes the reasoning of the model from its response.

    Parameters
    ----------
    response : str
        Response of the model

    Returns
    -------
    str
        Response without the reasoning
    """
    return response.split("</think>")[-1]


def load_judge(judge_model_name: ModelNames, config: Config) -> ChatModel:
    """
    Loads the model used for evaluation.

    Parameters
    ----------
    judge_model_name : ModelNames
        Name of the model used for evaluation
    config : Config
        Configuration

    Returns
    -------
    ChatModel
        Prepared model

    Raises
    ------
    typer.BadParameter
        Raised when the model name was not specified
    """
    if not judge_model_name:
        raise typer.BadParameter("--judge-model-name is required")
    judge = init_model_from_config(judge_model_name.value, config)
    judge.prepare_model()
    return judge


def ask_judge(judge: ChatModel, query: str) -> dict:
    """
    Sends the query to the judge and parses its JSON verdict.

    Parameters
    ----------
    judge : ChatModel
        Model used for evaluation
    query : str
        Prompt for the judge

    Returns
    -------
    dict
        Verdict of the judge, empty if it could not be parsed
    """
    response, _, _ = asyncio.run(
        judge.generate(
            query,
            context=[],
            history=None,
            raw=True,
            temperature=0,
        )
    )
    verdict = json_repair.loads(response)
    return verdict if isinstance(verdict, dict) else {}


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
    if len(test_files) != 2:
        raise typer.BadParameter("two --test-files arguments are required")
    judge = load_judge(judge_model_name, config)

    data = []
    for test_file in test_files:
        with open(test_file, "rt", encoding="utf-8") as f:
            data.append(json.load(f))

    results = []
    for case1, case2 in zip(data[0], data[1], strict=True):
        if case1["input"] != case2["input"]:
            raise ValueError("input must be the same for test cases")
        if case1["expected_output"] != case2["expected_output"]:
            raise ValueError("expected answer must be the same for test cases")

        query = comparison_prompt.format(
            metric=COMPARISON_METRICS[metric],
            question=case1["input"],
            expected_response=case1["expected_output"],
            answer1=strip_reasoning(case1["actual_output"]),
            answer2=strip_reasoning(case2["actual_output"]),
        )
        results.append(ask_judge(judge, query))

    result = {
        "models": [test_file.stem for test_file in test_files],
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
    """
    judge = load_judge(judge_model_name, config)

    with open(test_file, "rt", encoding="utf-8") as f:
        test_cases = json.load(f)

    results = []
    for case in tqdm.tqdm(test_cases, desc=test_file.stem):
        answer = strip_reasoning(case["actual_output"])
        query = grading_prompt.format(
            question=case["input"],
            expected_response=case["expected_output"],
            answer=answer,
        )
        verdict = ask_judge(judge, query)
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
def grade_all(
    test_files: list[Path],
    judge_model_name: ModelNames = None,
    result_dir: Path = Path(""),
    config: Path = Path("llm-analysis.toml"),
):
    """
    Grades multiple test files in parallel, one process per file.
    Grades of `<name>.json` are saved to `grades-<name>.json`.

    Parameters
    ----------
    test_files : list[Path]
        Paths to the files with test cases
    judge_model_name : ModelNames
        Name of the model used for evaluation
    result_dir : Path
        Path to the directory where grades will be saved
    config : Path
        Configuration.

    Raises
    ------
    typer.BadParameter
        Raised when the model name was not specified
    RuntimeError
        Raised when grading of any file failed
    """
    if not judge_model_name:
        raise typer.BadParameter("--judge-model-name is required")
    result_dir.mkdir(exist_ok=True, parents=True)
    processes = {
        test_file: subprocess.Popen(
            [
                sys.executable,
                "-m",
                "llm_document_analysis.evaluation.evaluate",
                "grade",
                "--judge-model-name",
                judge_model_name.value,
                "--test-file",
                str(test_file),
                "--result-file",
                str(result_dir / f"grades-{test_file.name}"),
                "--config",
                str(config),
            ],
            env=os.environ | {"TQDM_POSITION": str(position)},
        )
        for position, test_file in enumerate(test_files)
    }
    failed = [str(f) for f, p in processes.items() if p.wait() != 0]
    if failed:
        raise RuntimeError(f"Grading failed for: {', '.join(failed)}")


def run_comparison(
    judge: str,
    test_file_1: Path,
    test_file_2: Path,
    metric: ComparisonMetric,
    result_file: Path,
    config: Path,
):
    """
    Runs the comparison command in a separate process.

    Parameters
    ----------
    judge : str
        Name of the model used for evaluation
    test_file_1 : Path
        Path to the file with the first test cases
    test_file_2 : Path
        Path to the file with the second test cases
    metric : ComparisonMetric
        Metric used to evaluate responses
    result_file : Path
        Path to the file where results will be saved
    config : Path
        Configuration.
    """
    subprocess.run(
        [
            sys.executable,
            "-m",
            "llm_document_analysis.evaluation.evaluate",
            "comparison",
            "--judge-model-name",
            judge,
            "--test-files",
            str(test_file_1),
            "--test-files",
            str(test_file_2),
            "--metric",
            metric.value,
            "--result-file",
            str(result_file),
            "--config",
            str(config),
        ]
    )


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
    test_files = sorted(f for f in test_dir.iterdir() if f.suffix == ".json")
    for metric in ComparisonMetric:
        for model1 in test_files:
            for model2 in test_files:
                if model1 == model2:
                    continue
                for judge in judge_model_name:
                    name = f"{model1.stem}_{model2.stem}_{metric.value}"
                    result_file = result_dir / f"{name}_{judge}.json"
                    run_comparison(
                        judge, model1, model2, metric, result_file, config
                    )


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
    as parameters and compares models with the same name between them.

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
    test_files = sorted(f for f in test_dir_1.iterdir() if f.suffix == ".json")
    for metric in ComparisonMetric:
        for model1 in test_files:
            model2 = test_dir_2 / model1.name
            for judge in judge_model_name:
                name = f"{model1.stem}_{metric.value}_{judge}"
                run_comparison(
                    judge,
                    model1,
                    model2,
                    metric,
                    result_dir / f"{name}_1.json",
                    config,
                )
                run_comparison(
                    judge,
                    model2,
                    model1,
                    metric,
                    result_dir / f"{name}_2.json",
                    config,
                )
