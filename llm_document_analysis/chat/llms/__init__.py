# Copyright (c) 2026 Antmicro <www.antmicro.com>
#
# SPDX-License-Identifier: Apache-2.0


"""
Module containing wrappers for Large Language Models.
"""

from importlib import import_module, util
from pathlib import Path

# Do not import models if optional dependencies are missing
BACKEND_DEPS = {
    "vllm": "vllm",
    "transformers": "transformers",
    "llamacpp": "llama_cpp",
}

# Import/register models that have no optional dependencies
import_module("llm_document_analysis.chat.llms.debug.debug")
import_module("llm_document_analysis.chat.llms.openai")

for model_type, dependency in BACKEND_DEPS.items():
    if util.find_spec(dependency) is None:
        continue
    for path in (Path(__file__).parent / model_type).glob("*.py"):
        if not path.name.startswith("__"):
            import_module(
                f"llm_document_analysis.chat.llms.{model_type}.{path.stem}"
            )
