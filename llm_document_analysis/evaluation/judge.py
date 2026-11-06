# Copyright (c) 2026 Antmicro <www.antmicro.com>
#
# SPDX-License-Identifier: Apache-2.0


"""
Module evaluating model responses with LLM-as-a-judge and humans.
"""

import asyncio
import json
import subprocess
from collections import Counter
from pathlib import Path
from typing import Annotated

import json_repair
import typer

from llm_document_analysis.chat.llms.model_registry import (
    init_model_from_config,
)
from llm_document_analysis.cli import (
    CLICommand,
    config_option_skip_non_existing,
)
from llm_document_analysis.config import Config, Recommended
from llm_document_analysis.evaluation.metrics import (
    GRADES,
    ComparisonMetric,
    comparison_prompt,
    grading_prompt,
)
from llm_document_analysis.utils.global_types import ModelNames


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
