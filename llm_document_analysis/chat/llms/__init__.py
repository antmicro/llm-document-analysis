# Copyright (c) 2026 Antmicro <www.antmicro.com>
#
# SPDX-License-Identifier: Apache-2.0


"""
Module containing wrappers for Large Language Models.
"""

from importlib import import_module
from pathlib import Path

# Get all files in `vllm` and `transformers` module for automatic import
models = []
for model_type in ["vllm", "transformers", "llamacpp"]:
    models.extend(
        map(
            lambda name: (model_type, name),
            filter(
                lambda name: not name.startswith("__"),
                map(
                    lambda path: path.with_suffix("").name,
                    ((Path(__file__).parent) / model_type).glob("*.py"),
                ),
            ),
        )
    )

# Import/register models
import_module("llm_document_analysis.chat.llms.debug.debug")
import_module("llm_document_analysis.chat.llms.openai")

for model_type, name in models:
    import_module(f"llm_document_analysis.chat.llms.{model_type}.{name}")
