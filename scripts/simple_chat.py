# Copyright (c) 2026 Antmicro <www.antmicro.com>
#
# SPDX-License-Identifier: Apache-2.0


"""
Script for testing models on PDF documents.
"""

import subprocess
import sys

import yaml

CONFIG = sys.argv[1]
MODEL_LABEL = sys.argv[2]
DATASET = sys.argv[3]

if DATASET == "documentation":
    questions = [
        "How to use Kenning with Pipeline Manager?",
        "Describe Kenning Flow",
        "Which machine learning frameworks Kenning supports?",
        "Describe VTA synchoronization mechanism",
        "List parameters for number of bits",
        "What operating system APU uses?",
        "How to flash the board with Vivado?",
    ]
else:
    with open(f"dataset/{DATASET}/prompts.yml", "rt", encoding="utf-8") as f:
        dataset = yaml.safe_load(f)
    questions = [entry["question"] for entry in dataset["prompts"]]

command = [
    "python3",
    "-m",
    "llm_document_analysis",
    "chat",
    "--config",
    CONFIG,
    "--llm-model-name",
    MODEL_LABEL,
]
for q in questions:
    command.append("--questions")
    command.append(q)

result = subprocess.run(command)
if result.returncode != 0:
    raise RuntimeError("Chat did not finish successfully")
