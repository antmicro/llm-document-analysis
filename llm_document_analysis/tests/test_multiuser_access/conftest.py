# Copyright (c) 2026 Antmicro <www.antmicro.com>
#
# SPDX-License-Identifier: Apache-2.0


"""
Module for configuration of testing process.
"""

import logging
import os
import random
import secrets
import subprocess
import time

import pytest

from llm_document_analysis.chat.llms.debug.debug import (
    DebugModel,  # noqa: F401
)
from llm_document_analysis.chat.llms.model_registry import (
    get_model_names,
)
from llm_document_analysis.tests.test_multiuser_access.scenario import (
    Action,
    ActionType,
    Scenario,
)
from llm_document_analysis.utils.enum import enum_from_list


def pytest_addoption(parser):
    """Parses command line arguments for pytest."""
    parser.addoption(
        "--ip",
        action="store",
        default="0.0.0.0",
        help="IP address of the server running the backend.",
    )
    parser.addoption(
        "--port",
        action="store",
        default="7777",
        help="Port of the server running the backend.",
    )
    parser.addoption(
        "--llm-config",
        action="store",
        default="llm-analysis.toml",
        help="Absolute path to the TOML config.",
    )
    available_models = list(get_model_names())
    available_models.append("debug")
    available_models = tuple(available_models)
    parser.addoption(
        "--llm-name",
        action="store",
        default="debug",
        help="Name of the model that will be used.",
        choices=available_models,
    )


@pytest.fixture(autouse=True)
def skip_by_model(request, llm_name):
    """
    Skip tests, which should be run only for real LLM, not the debug model.
    """
    if request.node.get_closest_marker("skip_model"):
        if request.node.get_closest_marker("skip_model").args[0] == llm_name:
            pytest.skip(
                f"Skipped for the model `{llm_name}`. The test is not "
                "sutiable for this model."
            )


def pytest_configure(config):
    """Configure marker for skipping a given model."""
    config.addinivalue_line(
        "markers",
        "skip_model(llm_name): skip test for the debug model",
    )


@pytest.fixture(scope="module")
def ip(request):
    """Provides IP address of the server running the backend."""
    return request.config.getoption("--ip")


@pytest.fixture(scope="module")
def port(request):
    """
    Provides port of the server running the backend.
    """
    return int(request.config.getoption("--port"))


@pytest.fixture(scope="module")
def llm_config(request):
    """Provides the to the TOML configuration file."""
    return request.config.getoption("--llm-config")


@pytest.fixture(scope="module")
def llm_name(request):
    """
    Provides the name of the model. Either real
    one such as `llama` or `mistral`, or the mock-up
    called `debug`.
    """
    return request.config.getoption("--llm-name")


@pytest.fixture(scope="module")
def llm_model_name(llm_name):
    """
    Provides a proper value of `llm_model_name` for `run_server()`,
    taking it from the updated enum `ModelNames`.
    """
    ModelNames = enum_from_list(get_model_names(), "ModelName")
    return getattr(ModelNames, llm_name.upper())


@pytest.fixture(scope="function")
def run_server(llm_config, llm_model_name):
    """
    Starts a server when required for the multiuser tests.
    The server is started in a separate process.
    """
    timeout = 120  # seconds
    run_command = [
        "python3",
        "-m",
        "llm_document_analysis",
        "server",
        "--logger-verbosity",
        "INFO",
        "--config",
        llm_config,
        "--llm-model-name",
        llm_model_name,
    ]

    os.environ["JWT_SECRET"] = secrets.token_hex(32)

    with subprocess.Popen(
        args=run_command,
        env=dict(os.environ),
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    ) as server_process:
        start_time = time.time()
        logging.info("Starting server...")
        logging.info(f"{' '.join(run_command)}")
        for line in server_process.stdout:
            logging.info(str(line, "utf-8"))
            if "Model is prepared" in str(line):
                logging.info("Server started.")
                server_process.stdin.close()
                break
            if time.time() - start_time >= timeout:
                raise TimeoutError(
                    f"Fixture run_server did not started in {timeout}"
                    " seconds. It was stopped due exceeding its timeout."
                )

        yield
        server_process.terminate()
        del os.environ["JWT_SECRET"]
        logging.info("Server has stopped.")


@pytest.fixture(scope="package")
def dataset_name() -> str:
    """Provide dataset name for test purposes."""
    return "parametrized_scenarios"


@pytest.fixture
def random_session_duration() -> int:
    """Randomises a user's session duration."""
    min_duration = 30
    max_duration = 30
    return random.randint(min_duration, max_duration)


@pytest.fixture
def scenario_list(ip, port, random_session_duration, run_server):
    """
    Prepare a list of scenarios for further tests.

    Having regard to the fact that having more than one prompt per user,
    causes test to fail. Although server is responsive and no disconnects
    happen. This fixture sends at most a single prompt sending action.
    """
    max_users = 20
    actions = [
        Action(ActionType.ADD_DOCUMENT),
        Action(ActionType.LOAD_DOCUMENT),
        Action(ActionType.SEND_PROMPT, delay_before_next_action=10),
        Action(ActionType.UNLOAD_DOCUMENT),
        Action(ActionType.REMOVE_DOCUMENT),
    ]

    return [
        Scenario(
            actions=actions,
            randomize_questions_order=False,
            server_ip=ip,
            server_port=port,
            timeout=random_session_duration,
        )
        for _ in range(max_users)
    ]
