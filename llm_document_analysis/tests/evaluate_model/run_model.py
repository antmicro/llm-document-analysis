# Copyright (c) 2026 Antmicro <www.antmicro.com>
#
# SPDX-License-Identifier: Apache-2.0


"""
Script for testing one model on the dataset
used for generating the comparison report.
"""

import asyncio
import json
from time import perf_counter
from typing import Annotated

import tiktoken
import typer
from kenning.core.measurements import SystemStatsCollector

from llm_document_analysis.chat.llms.base import ChatModel
from llm_document_analysis.chat.llms.model_registry import (
    init_model_from_config,
)
from llm_document_analysis.cli import (
    CLICommand,
    config_option_skip_non_existing,
    create_group_and_app,
)
from llm_document_analysis.config import Config
from llm_document_analysis.db import Database
from llm_document_analysis.extract.scraping import (
    ensure_nltk_corpus,
)
from llm_document_analysis.retrieval.base import Retriever
from llm_document_analysis.retrieval.encoders.base import Encoder
from llm_document_analysis.retrieval.rerankers.base import Reranker
from llm_document_analysis.utils.global_types import ModelNames
from llm_document_analysis.utils.logger import Logger


@CLICommand([Encoder, Reranker, Retriever, ChatModel, type(Logger), Database])
def run_model(
    llm_model_name: ModelNames,
    config: Annotated[
        Config, config_option_skip_non_existing
    ] = "llm-analysis.toml",
):
    """
    Tests one model on the dataset.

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

    # Prepare model
    llm = init_model_from_config(llm_model_name.value, config)
    ensure_nltk_corpus()
    llm.prepare_model()

    encoding = tiktoken.get_encoding("cl100k_base")

    # Read data
    with open("input.json") as file:
        data = json.load(file)

    # Test the model on the dataset
    responses = []
    measurements = []
    for prompt, str_context in zip(data["prompts"], data["context"]):
        collector = SystemStatsCollector(prefix="session_utilization")
        collector.start()

        start = perf_counter()
        response, _, _ = asyncio.run(
            llm.generate(
                [prompt],
                context=str_context,
                history=None,
            )
        )
        duration = perf_counter() - start

        collector.stop()
        collector.join()
        step = collector.get_measurements()

        if type(response[0]) is tuple:
            _, response = response[0]
        else:
            response = response[0]

        step += {
            "target_inference_step": [duration],
            "target_inference_step_timestamp": [perf_counter()],
            "tokens": [len(encoding.encode(response))],
        }
        measurements.append(step)

        responses.append(str(response))
        Logger.info(f"{str(response)} \n")

    # Save results
    result = {
        "performance": [m.data for m in measurements],
        "responses": responses,
    }
    with open("output.json", "w") as file:
        json.dump(result, file, ensure_ascii=False)


group, app = create_group_and_app(__name__)

if __name__ == "__main__":
    app()
