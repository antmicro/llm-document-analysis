# Copyright (c) 2026 Antmicro <www.antmicro.com>
#
# SPDX-License-Identifier: Apache-2.0


"""
Script for comparing thinking vs non-thinking model.
"""

import json
import subprocess
from pathlib import Path

# Run inference
MODEL = "qwen-llamacpp"

VARIANTS = {
    "RAG.json": "scripts/configs/llm-analysis-no-filter.toml",
    "RAG-filter.json": "scripts/configs/llm-analysis.toml",
    "LightRAG.json": "scripts/configs/lightrag-no-filter.toml",
    "LightRAG-filter.json": "scripts/configs/lightrag.toml",
}
with open("order.json", "w") as f:
    json.dump([name.split(".")[0] for name in VARIANTS.keys()], f)

tmp_configs = []
for config in VARIANTS.values():
    tmp_config = f"scripts/configs/tmp-{Path(config).name}"
    with open(config, "r") as f:
        lines = f.readlines()
    with open(tmp_config, "w") as f:
        for line in lines:
            if not line.startswith("thinking"):
                f.write(line)
    tmp_configs.append(tmp_config)

OLD_RESULTS_ALL = Path("results_all")
OLD_RESULTS_CONTEXT = Path("results_context")
RESULTS_ALL = Path("results_all_thinking")
RESULTS_CONTEXT = Path("results_context_thinking")
RESULTS_ALL.mkdir(exist_ok=True, parents=True)
RESULTS_CONTEXT.mkdir(exist_ok=True, parents=True)
EVAL_ALL = Path("eval_all_thinking")
EVAL_CONTEXT = Path("eval_context_thinking")
EVAL_ALL.mkdir(exist_ok=True, parents=True)
EVAL_CONTEXT.mkdir(exist_ok=True, parents=True)

# Run inference with thinking

for name, config in zip(VARIANTS.keys(), tmp_configs):
    command = (
        f"python3 -m llm_document_analysis.evaluation.evaluate"
        f" run_inference --llm-model-name {MODEL}"
        f" --test-file {RESULTS_ALL / name} --config {config}"
    )
    subprocess.run(command, shell=True)

for name, config in zip(VARIANTS.keys(), tmp_configs):
    command = (
        f"python3 -m llm_document_analysis.evaluation.evaluate"
        f" run_inference --llm-model-name {MODEL}"
        f" --test-file {RESULTS_CONTEXT / name} --config {config}"
        f" --only-context"
    )
    subprocess.run(command, shell=True)

# Compare time and tokens

command = (
    f"python3 -m llm_document_analysis.evaluation.evaluate"
    f" time_comparison {OLD_RESULTS_ALL} {RESULTS_ALL}"
    f" --plot-file {EVAL_ALL}/time.png --order order.json"
)
subprocess.run(command, shell=True)

command = (
    f"python3 -m llm_document_analysis.evaluation.evaluate"
    f" time_comparison {OLD_RESULTS_CONTEXT} {RESULTS_CONTEXT}"
    f" --plot-file {EVAL_CONTEXT}/time.png --order order.json"
)
subprocess.run(command, shell=True)

# Evaluate response

JUDGE_MODELS = [
    "gemma-llamacpp",
]

command = (
    f"python3 -m llm_document_analysis.evaluation.evaluate"
    f" compare_equivalent {OLD_RESULTS_ALL} {RESULTS_ALL}"
    f" --result-dir {EVAL_ALL}"
    f" --config scripts/configs/judges.toml "
)
command += " ".join([f"--judge-model-name {model}" for model in JUDGE_MODELS])
subprocess.run(command, shell=True)

command = (
    f"python3 -m llm_document_analysis.evaluation.evaluate"
    f" compare_equivalent {OLD_RESULTS_CONTEXT} {RESULTS_CONTEXT}"
    f" --result-dir {EVAL_CONTEXT}"
    f" --config scripts/configs/judges.toml "
)
command += " ".join([f"--judge-model-name {model}" for model in JUDGE_MODELS])
subprocess.run(command, shell=True)

command = (
    f"python3 -m llm_document_analysis.evaluation.evaluate"
    f" visualize {EVAL_ALL} --plot-dir {EVAL_ALL} --order order.json"
    f" --latex {EVAL_ALL}/result.tex --markdown {EVAL_ALL}/result.md"
)
subprocess.run(command, shell=True)

command = (
    f"python3 -m llm_document_analysis.evaluation.evaluate"
    f" visualize {EVAL_CONTEXT} --plot-dir {EVAL_CONTEXT} --order order.json"
    f" --latex {EVAL_CONTEXT}/result.tex --markdown {EVAL_CONTEXT}/result.md"
)
subprocess.run(command, shell=True)
