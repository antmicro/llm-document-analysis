# Copyright (c) 2026 Antmicro <www.antmicro.com>
#
# SPDX-License-Identifier: Apache-2.0


"""
Script for running all measurements.
"""

import json
import subprocess
from pathlib import Path

# Configuration
MODEL = "qwen-llamacpp"

VARIANTS = {
    "RAG.json": "scripts/configs/llm-analysis-no-filter.toml",
    "RAG-filter.json": "scripts/configs/llm-analysis.toml",
    "LightRAG.json": "scripts/configs/lightrag-no-filter.toml",
    "LightRAG-filter.json": "scripts/configs/lightrag.toml",
}
with open("order.json", "w") as f:
    json.dump([name.split(".")[0] for name in VARIANTS.keys()], f)

RESULTS_ALL = Path("results_all")
RESULTS_CONTEXT = Path("results_context")
RESULTS_ALL.mkdir(exist_ok=True, parents=True)
RESULTS_CONTEXT.mkdir(exist_ok=True, parents=True)
EVAL_ALL = Path("eval_all")
EVAL_CONTEXT = Path("eval_context")
EVAL_ALL.mkdir(exist_ok=True, parents=True)
EVAL_CONTEXT.mkdir(exist_ok=True, parents=True)

# Run inference

for name, config in VARIANTS.items():
    command = (
        f"python3 -m llm_document_analysis.evaluation.evaluate"
        f" run_inference --llm-model-name {MODEL}"
        f" --test-file {RESULTS_ALL / name} --config {config}"
    )
    subprocess.run(command, shell=True)

for name, config in VARIANTS.items():
    command = (
        f"python3 -m llm_document_analysis.evaluation.evaluate"
        f" run_inference --llm-model-name {MODEL}"
        f" --test-file {RESULTS_CONTEXT / name} --config {config}"
        f" --only-context"
    )
    subprocess.run(command, shell=True)

# Evaluate response
JUDGE_MODELS = [
    "mistral-llamacpp",
    "gemma-llamacpp",
    "qwen-llamacpp",
]

command = (
    f"python3 -m llm_document_analysis.evaluation.evaluate"
    f" compare_all {RESULTS_ALL} --result-dir {EVAL_ALL}"
    f" --config scripts/configs/judges.toml "
)
command += " ".join([f"--judge-model-name {model}" for model in JUDGE_MODELS])
subprocess.run(command, shell=True)

command = (
    f"python3 -m llm_document_analysis.evaluation.evaluate"
    f" compare_all {RESULTS_CONTEXT} --result-dir {EVAL_CONTEXT}"
    f" --config scripts/configs/judges.toml "
)
command += " ".join([f"--judge-model-name {model}" for model in JUDGE_MODELS])
subprocess.run(command, shell=True)

command = (
    f"python3 -m llm_document_analysis.evaluation.evaluate"
    f" visualize {EVAL_ALL} --plot-dir {EVAL_ALL} --order order.json"
)
subprocess.run(command, shell=True)

command = (
    f"python3 -m llm_document_analysis.evaluation.evaluate"
    f" visualize {EVAL_CONTEXT} --plot-dir {EVAL_CONTEXT} --order order.json"
)
subprocess.run(command, shell=True)

# Evaluate retrieval

command = (
    f"python3 -m llm_document_analysis.evaluation.evaluate"
    f" retrieval {RESULTS_ALL}"
    f" --result-file result-all.json"
    f" --plot-file {EVAL_ALL}/retrieval.png --order order.json"
)
subprocess.run(command, shell=True)

command = (
    f"python3 -m llm_document_analysis.evaluation.evaluate"
    f" retrieval {RESULTS_ALL} --tokenize"
    f" --result-file result-all-tokens.json"
    f" --plot-file {EVAL_ALL}/retrieval-tokens.png --order order.json"
)
subprocess.run(command, shell=True)

command = (
    f"python3 -m llm_document_analysis.evaluation.evaluate"
    f" retrieval {RESULTS_CONTEXT}"
    f" --result-file result-context.json"
    f" --plot-file {EVAL_CONTEXT}/retrieval.png --order order.json"
)
subprocess.run(command, shell=True)

command = (
    f"python3 -m llm_document_analysis.evaluation.evaluate"
    f" retrieval {RESULTS_CONTEXT} --tokenize"
    f" --result-file result-context-tokens.json"
    f" --plot-file {EVAL_CONTEXT}/retrieval-tokens.png --order order.json"
)
subprocess.run(command, shell=True)

# Visualize inference time

command = (
    f"python3 -m llm_document_analysis.evaluation.evaluate"
    f" time_plots {RESULTS_ALL}"
    f" --plot-file {EVAL_ALL}/time.png --order order.json"
)
subprocess.run(command, shell=True)

command = (
    f"python3 -m llm_document_analysis.evaluation.evaluate"
    f" time_plots {RESULTS_CONTEXT}"
    f" --plot-file {EVAL_CONTEXT}/time.png --order order.json"
)
subprocess.run(command, shell=True)
