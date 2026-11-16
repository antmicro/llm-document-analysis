# Copyright (c) 2026 Antmicro <www.antmicro.com>
#
# SPDX-License-Identifier: Apache-2.0


"""
Module visualizing evaluation results.
"""

import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any, Optional

import tiktoken
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.pyplot import close, subplots
from pandas import DataFrame
from seaborn import barplot, heatmap, light_palette

from llm_document_analysis.cli import CLICommand
from llm_document_analysis.evaluation.metrics import GRADES


def load_order(order: Optional[Path]) -> Optional[list[str]]:
    """
    Loads the order of the models on the plots.

    Parameters
    ----------
    order : Optional[Path]
        Path to the JSON file listing models in correct order

    Returns
    -------
    Optional[list[str]]
        Names of the models, None if the order was not specified
    """
    if order is None:
        return None
    with open(order) as f:
        return json.load(f)


def load_json_files(directory: Path) -> Iterator[tuple[Path, Any]]:
    """
    Loads JSON files from the directory.

    Parameters
    ----------
    directory : Path
        Path to the directory with JSON files

    Yields
    ------
    tuple[Path, Any]
        Path to the file and its content
    """
    for path in directory.iterdir():
        if path.suffix != ".json":
            continue
        with open(path, "rt", encoding="utf-8") as f:
            yield path, json.load(f)


def save_figure(fig: Figure, path: Path):
    """
    Saves the figure to the file and closes it.

    Parameters
    ----------
    fig : Figure
        Figure to save
    path : Path
        Path to the file where the figure will be saved
    """
    fig.tight_layout()
    fig.savefig(path)
    close(fig)


def save_barplot(
    rows: list[dict],
    y: str,
    hue: str,
    title: str,
    plot_file: Path,
    order: Optional[list[str]],
    ylim: Optional[tuple[float, float]] = None,
):
    """
    Draws a bar plot of values for each model and saves it.

    Parameters
    ----------
    rows : list[dict]
        Plotted values, each with the model, the value and its category
    y : str
        Name of the value
    hue : str
        Name of the category
    title : str
        Title for the plot
    plot_file : Path
        Path to the file where the plot will be saved
    order : Optional[list[str]]
        Names of the models in correct order
    ylim : Optional[tuple[float, float]]
        Range of the values axis
    """
    fig, ax = subplots(figsize=(10, 8))
    barplot(DataFrame(rows), x="model", y=y, hue=hue, order=order, ax=ax)
    ax.set_title(title)
    if ylim:
        ax.set_ylim(*ylim)
    save_figure(fig, plot_file)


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
    results = {}
    rows = []
    encoding = tiktoken.get_encoding("cl100k_base")

    for test_file, test_cases in load_json_files(test_dir):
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
                scores = {
                    "prompt": prompt_recall,
                    "expected response": expected_recall,
                }
            else:
                expected = set(
                    Path(path).name for path in case["expected_sources"]
                )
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
                scores = {"precision": precision, "recall": recall, "f1": f1}
            for metric, score in scores.items():
                rows.append(
                    {
                        "prompt": case["input"],
                        "model": test_file.stem,
                        "score": score,
                        "metric": metric,
                    }
                )

    name = "token" if tokenize else "document"
    metric = " recall" if tokenize else ""
    save_barplot(
        rows,
        "score",
        "metric",
        f"Retrieval quality: {name}-level{metric}",
        plot_file,
        load_order(order),
        ylim=(0, 1),
    )


@CLICommand([])
def image_categories(result_dir: Path):
    """
    Prints the score of each condition for every category of the dataset.

    Parameters
    ----------
    result_dir : Path
        Path to the directory with grades
    """
    rows = []
    for path in sorted(result_dir.glob("grades-*.json")):
        with open(path, "rt", encoding="utf-8") as f:
            results = json.load(f)["results"]
        for result in results:
            rows.append(
                {
                    "category": Path(result["expected_sources"][0]).parts[0],
                    "condition": path.stem.removeprefix("grades-"),
                    "score": GRADES.get(result["grade"], 0),
                }
            )

    data = DataFrame(rows)
    table = data.pivot_table(
        index="category", columns="condition", values="score"
    )
    table.loc["total"] = data.groupby("condition")["score"].mean()
    counts = data.groupby(["category", "condition"]).size().unstack()
    counts = counts.max(axis=1)
    counts["total"] = counts.sum()
    formats = ["", ".0f"] + [".2f"] * len(table.columns)
    table.insert(0, "questions", counts)
    print(table.to_markdown(floatfmt=formats))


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
    times = {
        "retrieval time": "retrieval_time",
        "LLM time": "llm_time",
        "total time": "total_time",
    }
    rows = []
    for test_file, test_cases in load_json_files(test_dir):
        for case in test_cases:
            for metric, key in times.items():
                rows.append(
                    {
                        "prompt": case["input"],
                        "model": test_file.stem,
                        "time [s]": case[key],
                        "metric": metric,
                    }
                )

    save_barplot(
        rows,
        "time [s]",
        "metric",
        "Inference time",
        plot_file,
        load_order(order),
    )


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
    encoding = tiktoken.get_encoding("cl100k_base")

    time_rows = []
    token_rows = []
    for test_file, test_cases_1 in load_json_files(test_dir_1):
        test_file_2 = test_dir_2 / test_file.name
        with open(test_file_2, "rt", encoding="utf-8") as f:
            test_cases_2 = json.load(f)
        for case1, case2 in zip(test_cases_1, test_cases_2):
            times = {
                "reasoning off": case1["llm_time"],
                "reasoning on": case2["llm_time"],
            }
            for version, llm_time in times.items():
                time_rows.append(
                    {
                        "prompt": case1["input"],
                        "model": test_file.stem,
                        "time [s]": llm_time,
                        "version": version,
                    }
                )
            texts = {"response: reasoning off": case1["actual_output"]}
            if "</think>" in case2["actual_output"]:
                reasoning, response = case2["actual_output"].split("</think>")
                texts["response: reasoning on"] = response
                texts["reasoning"] = reasoning
            else:
                print("no token!")
            for version, text in texts.items():
                token_rows.append(
                    {
                        "prompt": case1["input"],
                        "model": test_file.stem,
                        "token count": len(encoding.encode(text)),
                        "version": version,
                    }
                )

    order_list = load_order(order)
    save_barplot(
        time_rows,
        "time [s]",
        "version",
        "LLM inference time",
        time_plot_file,
        order_list,
    )
    save_barplot(
        token_rows,
        "token count",
        "version",
        "Token usage",
        token_plot_file,
        order_list,
    )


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
    order_list = load_order(order)
    all_results = {}
    all_models = []

    for file, data in load_json_files(result_dir):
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
            save_figure(fig, plot_dir / "correctness.png")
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
    save_figure(fig, plot_dir / "other-metrics.png")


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
