# Copyright (c) 2026 Antmicro <www.antmicro.com>
#
# SPDX-License-Identifier: Apache-2.0


"""
Module visualizing evaluation results.
"""

import json
from pathlib import Path
from typing import Optional

import tiktoken
from matplotlib.axes import Axes
from matplotlib.pyplot import close, subplots
from pandas import DataFrame
from seaborn import barplot, heatmap, light_palette

from llm_document_analysis.cli import CLICommand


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
