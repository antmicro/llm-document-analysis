# Copyright (c) 2026 Antmicro <www.antmicro.com>
#
# SPDX-License-Identifier: Apache-2.0


"""
Module contains parametrized tests checking relevance of used documents by LLM
or its debug version.
"""
import logging
import os
from importlib.resources import files

import pytest

from llm_document_analysis.tests.test_multiuser_access.scenario import (
    Action,
    ActionType,
    Scenario,
)
from llm_document_analysis.tests.test_multiuser_access.wrappers import (
    adjust_timeout,
    message_capturing_wrapper,
    run_processes,
)
from llm_document_analysis.utils.dataset.loader import DatasetLoader
from llm_document_analysis.utils.dataset.strategies import SourceRegex


@pytest.fixture
def relevance_form(dataset_name) -> list:
    """Provide list of question and relevant sources."""
    source_directory = files(
        "llm_document_analysis.tests.test_multiuser_access"
    )

    assert source_directory.is_dir(), (
        f"Test directory `{source_directory}` has to be directory"
        " (not a file)."
    )

    loader = DatasetLoader(basepath=source_directory)

    source = files(
        "llm_document_analysis.tests.test_multiuser_access"
    ).joinpath("test_dataset.yaml")
    loader.add_source(source)

    loader.current_dataset = dataset_name

    verification_form = []
    for item in loader.parse(SourceRegex()):
        question = item.question
        filename = ""
        for document in item.sources:
            filename = document.path

        verification_form.append(
            {
                "question": question,
                "relevant_file": filename,
            }
        )

    return verification_form


def spawn_scenario_with_documents(
    ip: str, port: int, requested_scenarios: int, questions: list[str]
) -> list:
    """
    Spawn instances of `Scenario` having all the documents available
    document loaded to the context.
    """
    dataset_entries = 6
    if requested_scenarios > dataset_entries:
        raise ValueError(
            "Too many scenarios were requested. "
            "Request less scenarios or extend YAML dataset."
        )

    add_documents = [
        Action(ActionType.ADD_DOCUMENT) for _ in range(dataset_entries)
    ]
    load_documents = [
        Action(ActionType.LOAD_DOCUMENT) for _ in range(dataset_entries)
    ]

    scenarios: list[Scenario] = []

    # Assign a single question (prompt) to a scenario.
    for question, _ in zip(questions, range(requested_scenarios)):
        actions: list[Action] = [
            *add_documents,
            *load_documents,
            Action(ActionType.SEND_PROMPT, suggested_prompt=question),
        ]
        scenarios.append(
            Scenario(
                actions=actions,
                server_ip=ip,
                server_port=port,
            )
        )

    return scenarios


# Testing relevance makes sense when document ranker is used,
# which is not the case in `debug` model. So, we skip it.
@pytest.mark.stress_test
@pytest.mark.skip_model("debug")
@pytest.mark.xdist_group(name="multiuser")
@pytest.mark.parametrize("user_count", [2, 3, 4, 5])
def test_responses_relevance(
    user_count: int,
    run_server,
    ip,
    port,
    relevance_form,
):
    """
    Tests relevance of the responses to the posed questions.

    Testing is performed by checking presence of documents of
    that were added and are highly relevant to the LLM's context.
    Failed a test means the model did not use a highly
    appropriate document.
    """
    questions = [entry["question"] for entry in relevance_form]
    scenarios = spawn_scenario_with_documents(
        requested_scenarios=user_count,
        ip=ip,
        port=port,
        questions=questions,
    )
    scenarios = adjust_timeout(scenarios)
    assert len(scenarios) == user_count

    all_responses = run_processes(
        scenarios=scenarios, wrapper=message_capturing_wrapper
    )

    logging.debug("ALL responses: %s", all_responses)

    filenames = [entry["relevant_file"] for entry in relevance_form]
    for user_responses in all_responses:
        for response in user_responses:
            # Skip non-prompt responses
            if "message" not in response:
                continue

            contains = any(
                os.path.basename(filename) in response["message"]
                for filename in filenames
            )

            assert (
                contains
            ), f"Response: `{user_responses}` did not use a relevant file."
